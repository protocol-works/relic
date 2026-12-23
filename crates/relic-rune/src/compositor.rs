//! Modifier trait ([`RelicAppExt`]), configuration ([`RelicConfig`]), frame context
//! ([`RelicFrame`]), and multi-slot Rune GPU compositor ([`RelicCompositor`]).

#[cfg(feature = "xr")]
mod xr;

use std::collections::HashMap;
use std::fmt;

use relic::prelude::{
    Camera, Key3d, OrbitSpec, OutlineConfig, PostProcessConfig, RenderStats, Renderer, Scene,
    SceneHost, SpringCamera, TargetFormats, TextureBudget, Vec2, Vec3, ViewportPool, WarmBudget,
    WarmProgress, wgpu,
};
use relic::render::{
    HDR_COMPACT_FEATURES, SHADER_F16_FEATURES, SUBGROUP_FEATURES, supports_hdr_compact,
    supports_shader_f16, supports_subgroups,
};
use rune::compose::{Compositor, DeviceKey, Frame};
use rune::{App, Env, Runtime};

use crate::elements::DEFAULT_ORBIT_SENSITIVITY;
use crate::mailbox::{
    SceneInitFn, SceneSlotSpec, SceneSyncFn, SlotInput, clear_slots_runtime_state,
    is_retained_slot, lookup_slot_key, prune_evicted_slots, publish_slot_snapshot,
    pull_slot_frame_into, pull_ui_sync_registration,
};

/// Idle frame eviction horizon for unmounted GPU viewport slots (`~2` seconds at `60 FPS`).
const IDLE_SLOT_EVICT_FRAMES: u64 = 120;

type TickCallback<S> = Box<dyn FnMut(&mut S, f32)>;
type AnimatingPred<S> = Box<dyn Fn(&S) -> bool>;
type FrameHook<S> = Box<dyn FnMut(&mut S, &mut RelicFrame<'_>)>;
type ReleaseGpuHook = Box<dyn FnMut()>;

/// Optional configuration passed to [`RelicAppExt::with_relic_config`] or
/// [`RelicCompositor::with_config`].
///
/// Enables HDR [`PostProcessConfig::default`] out of the box and supports application-level tick
/// hooks, custom animation liveness predicates, GPU device-loss release callbacks, and low-level
/// [`RelicFrame`] access for custom compute or retained 3D passes.
pub struct RelicConfig<S: 'static> {
    pub(crate) formats: TargetFormats,
    pub(crate) default_post_processing: Option<PostProcessConfig>,
    pub(crate) texture_budget: TextureBudget,
    pub(crate) render_scale: f32,
    pub(crate) features: wgpu::Features,
    pub(crate) on_tick: Option<TickCallback<S>>,
    pub(crate) is_animating: Option<AnimatingPred<S>>,
    pub(crate) on_frame: Option<FrameHook<S>>,
    pub(crate) on_prewarm: Option<FrameHook<S>>,
    pub(crate) on_release_gpu: Option<ReleaseGpuHook>,
}

impl<S: 'static> fmt::Debug for RelicConfig<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelicConfig")
            .field("formats", &self.formats)
            .field("default_post_processing", &self.default_post_processing)
            .field("render_scale", &self.render_scale)
            .field("features", &self.features)
            .finish_non_exhaustive()
    }
}

impl<S: 'static> Default for RelicConfig<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: 'static> RelicConfig<S> {
    /// Creates a default configuration with `4×` MSAA [`TargetFormats::default`], HDR
    /// [`PostProcessConfig::default`] (including gold selection outlines for `.set_outlined(true)`
    /// nodes), and `wgpu::Features::empty()`.
    pub fn new() -> Self {
        let mut post = PostProcessConfig::default();
        post.outline = OutlineConfig::gold(2.5);
        Self {
            formats: TargetFormats::default(),
            default_post_processing: Some(post),
            texture_budget: TextureBudget::unlimited(),
            render_scale: 1.0,
            features: wgpu::Features::empty(),
            on_tick: None,
            is_animating: None,
            on_frame: None,
            on_prewarm: None,
            on_release_gpu: None,
        }
    }

    /// Creates a fast-cold-start web preset with `1×` MSAA ([`TargetFormats::single_sample`]),
    /// HDR Bloom + `FXAA` (with `SSAO` and selection outlines disabled by default to avoid
    /// compiling their WGSL pipelines on Frame 1), and `wgpu::Features::empty()`.
    pub fn web() -> Self {
        let mut post = PostProcessConfig::default();
        post.ssao.enabled = false;
        post.fxaa = true;
        post.outline = OutlineConfig::default();
        Self {
            formats: TargetFormats::single_sample(),
            default_post_processing: Some(post),
            texture_budget: TextureBudget::unlimited(),
            render_scale: 1.0,
            features: wgpu::Features::empty(),
            on_tick: None,
            is_animating: None,
            on_frame: None,
            on_prewarm: None,
            on_release_gpu: None,
        }
    }

    /// Overrides the default HDR [`PostProcessConfig`] inherited by all 3D viewport slots (`None`
    /// disables HDR post-processing by default).
    #[must_use]
    pub fn post_processing(mut self, config: Option<PostProcessConfig>) -> Self {
        self.default_post_processing = config;
        self
    }

    /// Overrides the offscreen MSAA / color / depth [`TargetFormats`] for newly created slots.
    #[must_use]
    pub fn formats(mut self, formats: TargetFormats) -> Self {
        self.formats = formats;
        self
    }

    /// Sets the 2D [`TextureBudget`] applied to all 3D viewport slots created by the compositor.
    #[must_use]
    pub fn texture_budget(mut self, budget: TextureBudget) -> Self {
        self.texture_budget = budget;
        self
    }

    /// Sets the initial [`ViewportPool::render_scale`] (`0.25..=1.0`, default `1.0`) applied to
    /// all 3D viewport slots created by the compositor.
    #[must_use]
    pub fn render_scale(mut self, scale: f32) -> Self {
        self.render_scale = if scale.is_finite() {
            scale.clamp(ViewportPool::MIN_RENDER_SCALE, 1.0)
        } else {
            1.0
        };
        self
    }

    /// Opts into (`true`) or out of (`false`) compact 32-bit `Rg11b10Ufloat` HDR rendering
    /// ([`HDR_COMPACT_FEATURES`]), halving HDR color/bloom/post-FX memory bandwidth on adapters
    /// that support `RG11B10UFLOAT_RENDERABLE` while falling back cleanly to `Rgba16Float`
    /// otherwise.
    ///
    /// Updates both the requested [`wgpu::Features`] mask (preserving any other features already
    /// configured) and [`PostProcessConfig::hdr_compact`] on the default post-processing config
    /// when enabled.
    #[must_use]
    pub fn with_hdr_compact(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= HDR_COMPACT_FEATURES;
        } else {
            self.features.remove(HDR_COMPACT_FEATURES);
        }
        if let Some(post) = &mut self.default_post_processing {
            post.hdr_compact = enabled;
        }
        self
    }

    /// Opts into (`true`) or out of (`false`) half-precision WGSL `enable f16;` shader execution
    /// ([`SHADER_F16_FEATURES`]), selecting `f16` PBR BRDF and post-processing fast paths on
    /// adapters that support `SHADER_F16` while falling back cleanly to `f32` otherwise.
    #[must_use]
    pub fn with_shader_f16(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= SHADER_F16_FEATURES;
        } else {
            self.features.remove(SHADER_F16_FEATURES);
        }
        self
    }

    /// Opts into (`true`) or out of (`false`) subgroup collective operations
    /// ([`SUBGROUP_FEATURES`]), scalarizing clustered forward light loops via `subgroupOr` on
    /// adapters that support `SUBGROUP` while falling back cleanly to per-lane masks otherwise.
    #[must_use]
    pub fn with_subgroups(mut self, enabled: bool) -> Self {
        if enabled {
            self.features |= SUBGROUP_FEATURES;
        } else {
            self.features.remove(SUBGROUP_FEATURES);
        }
        self
    }

    /// Requests optional `wgpu::Features` when supported by the host adapter (`empty()` by default).
    ///
    /// Rune owns the device and enables the subset of `features` its adapter offers, so asking
    /// can never fail and Relic keeps working without them.
    ///
    /// # Compressed textures
    ///
    /// Pass [`TEXTURE_COMPRESSION_FEATURES`](relic::render::TEXTURE_COMPRESSION_FEATURES) to keep
    /// block-compressed textures (BC and ASTC, for example decoded from KTX2) compressed in GPU
    /// memory; without the features every texture is uploaded as RGBA8:
    ///
    /// ```no_run
    /// use relic_rune::prelude::*;
    ///
    /// # #[derive(Default)]
    /// # struct AppState;
    /// let config = RelicConfig::<AppState>::new().features(TEXTURE_COMPRESSION_FEATURES);
    /// ```
    ///
    /// This is off by default because it has a cost on macOS: Rune's native Metal backend, the
    /// default there, offers neither BC nor ASTC. When a compositor wants a feature that backend
    /// lacks, Rune draws the **whole app** (2D UI included) with wgpu instead and reports a
    /// one-time `GpuBackendFeatureFallback` diagnostic. Opt in when texture memory matters more
    /// to your app than Rune's native renderer; on other platforms Rune already draws with wgpu
    /// and the request is free.
    #[must_use]
    pub fn features(mut self, features: wgpu::Features) -> Self {
        self.features = features;
        self
    }

    /// Registers a per-frame simulation callback `(state, dt_seconds)` invoked before 3D slots are
    /// synchronized and encoded.
    #[must_use]
    pub fn on_tick(mut self, hook: impl FnMut(&mut S, f32) + 'static) -> Self {
        self.on_tick = Some(Box::new(hook));
        self
    }

    /// Registers a custom liveness predicate OR'd with automatic `cx.time()` and damped `.orbit`
    /// camera motion detection.
    #[must_use]
    pub fn is_animating(mut self, predicate: impl Fn(&S) -> bool + 'static) -> Self {
        self.is_animating = Some(Box::new(predicate));
        self
    }

    /// Registers a per-frame GPU rendering hook `(state, frame)` for advanced retained [`Scene`]s
    /// or custom GPU compute passes (such as `GpuParticleSystem` and `GpuSpringCloth`).
    #[must_use]
    pub fn on_frame(mut self, hook: impl FnMut(&mut S, &mut RelicFrame<'_>) + 'static) -> Self {
        self.on_frame = Some(Box::new(hook));
        self
    }

    /// Registers an opt-in per-frame pre-warm hook `(state, frame)` invoked after mounted 3D slots
    /// are encoded so applications can stream-warm upcoming [`Scene`]s via
    /// [`RelicFrame::warm_scene`] or [`RelicFrame::warm_retained_scene`] across frames without
    /// single-frame WebGPU hitches.
    #[must_use]
    pub fn on_prewarm(mut self, hook: impl FnMut(&mut S, &mut RelicFrame<'_>) + 'static) -> Self {
        self.on_prewarm = Some(Box::new(hook));
        self
    }

    /// Registers a cleanup callback invoked whenever [`Compositor::release_gpu`] runs or Rune
    /// recreates its `wgpu::Device` (`DeviceKey` change).
    #[must_use]
    pub fn on_release_gpu(mut self, hook: impl FnMut() + 'static) -> Self {
        self.on_release_gpu = Some(Box::new(hook));
        self
    }
}

#[derive(Clone, Copy, Debug)]
struct MountedSlotInfo {
    mark: u32,
    logical_rect: [f32; 4],
    pixel_size: (u32, u32),
    data: [f32; 4],
}

fn collect_mounted_slots_into<S: 'static>(rt: &Runtime<S>, out: &mut Vec<MountedSlotInfo>) {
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

/// Per-frame GPU context passed to [`RelicConfig::on_frame`] for hybrid retained scenes, multi-slot
/// editors, and custom GPU compute passes.
pub struct RelicFrame<'a> {
    dt: f32,
    scale: f32,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    encoder: &'a mut wgpu::CommandEncoder,
    surface_format: wgpu::TextureFormat,
    layer_format: wgpu::TextureFormat,
    pool: &'a mut ViewportPool,
    mounted_slots: &'a [MountedSlotInfo],
    animating: bool,
    invalidate_ui: bool,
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
    /// render targets ([`HDR_COMPACT_FEATURES`]).
    #[inline]
    pub fn supports_hdr_compact(&self) -> bool {
        supports_hdr_compact(self.device)
    }

    /// Returns `true` when the active `wgpu::Device` supports half-precision WGSL `enable f16;`
    /// shader execution ([`SHADER_F16_FEATURES`]).
    #[inline]
    pub fn supports_shader_f16(&self) -> bool {
        supports_shader_f16(self.device)
    }

    /// Returns `true` when the active `wgpu::Device` supports subgroup collective operations
    /// ([`SUBGROUP_FEATURES`]).
    #[inline]
    pub fn supports_subgroups(&self) -> bool {
        supports_subgroups(self.device)
    }

    /// Mutable access to the underlying multi-slot [`ViewportPool`].
    #[inline]
    pub fn pool_mut(&mut self) -> &mut ViewportPool {
        self.pool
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

struct RetainedSlotState<S: 'static> {
    host: SceneHost<S>,
    init_fn: Option<SceneInitFn>,
    sync_fn: Option<SceneSyncFn<S>>,
    orbit_rig: Option<SpringCamera>,
    authored_orbit: Option<OrbitSpec>,
    spec_orbit: Option<OrbitSpec>,
    postfx_override: Option<Option<PostProcessConfig>>,
    ui_observes_hover: bool,
    ui_queries_3d_projection: bool,
    last_published_vp: Option<[f32; 16]>,
    last_published_rect: Option<[f32; 4]>,
    initialized: bool,
    last_seen_epoch: u64,
}

impl<S: 'static> Default for RetainedSlotState<S> {
    fn default() -> Self {
        Self {
            host: SceneHost::new(),
            init_fn: None,
            sync_fn: None,
            orbit_rig: None,
            authored_orbit: None,
            spec_orbit: None,
            postfx_override: None,
            ui_observes_hover: false,
            ui_queries_3d_projection: false,
            last_published_vp: None,
            last_published_rect: None,
            initialized: false,
            last_seen_epoch: 0,
        }
    }
}

impl<S: 'static> RetainedSlotState<S> {
    fn apply_spec(
        &mut self,
        spec: SceneSlotSpec<S>,
        el_postfx_override: Option<Option<PostProcessConfig>>,
    ) {
        self.spec_orbit = spec.orbit;
        self.postfx_override = el_postfx_override.or(spec.postfx_override);
        self.init_fn = spec.init;
        self.sync_fn = spec.sync;
        self.host.set_on_click(spec.on_click);
        self.host.set_on_background_click(spec.on_background_click);
        self.host.set_on_hover(spec.on_hover);
        self.host.set_on_hover_change(spec.on_hover_change);
    }
}

#[inline]
fn rig_is_moving(rig: &SpringCamera) -> bool {
    !(rig.yaw.is_settled(1e-4)
        && rig.pitch.is_settled(1e-4)
        && rig.distance.is_settled(1e-4)
        && rig.focus.is_settled(1e-4))
}

#[inline]
fn make_orbit_rig(spec: OrbitSpec) -> SpringCamera {
    let min_d = (spec.distance * 0.08).clamp(0.05, 0.5);
    let max_d = (spec.distance * 12.0).max(50.0);
    let mut rig = SpringCamera::new(spec.target, spec.yaw, spec.pitch, spec.distance)
        .with_fov_y(spec.fov_y)
        .with_distance_limits(min_d, max_d);
    rig.snap_to(spec.target, spec.yaw, spec.pitch, spec.distance);
    rig
}

#[inline]
fn decode_effect_data_orbit(data: [f32; 4]) -> Option<OrbitSpec> {
    if data[3].is_finite() && data[3] > 0.0 {
        Some(OrbitSpec::new(
            Vec3::new(data[0], data[1], data[2]),
            data[3],
        ))
    } else {
        None
    }
}

struct ReconcileOutcome {
    needs_ui_sync: bool,
    any_animating: bool,
    any_ui_tracks_3d: bool,
}

/// Multi-slot Relic 3D compositor implementing [`rune::compose::Compositor<S>`].
///
/// Automatically discovers retained [`.with_scene3d(...)`](crate::RelicElExt::with_scene3d) and
/// [`canvas3d`](crate::canvas3d) elements each frame, runs `.init` once on mount, runs `.sync`
/// only when state/view/time changes (skipping `.sync` completely on pure `.orbit(...)` camera
/// drag/inertia frames), skips hover raycasts when no hover observer is active, encodes offscreen
/// 4× MSAA + HDR [`ViewportPool`] passes, and blits them into Rune's painter stream.
pub struct RelicCompositor<S: 'static> {
    config: RelicConfig<S>,
    device_key: Option<DeviceKey>,
    pool: ViewportPool,
    slots: HashMap<u32, RetainedSlotState<S>>,
    mounted_scratch: Vec<MountedSlotInfo>,
    inputs_scratch: Vec<SlotInput>,
    hovered_chain_scratch: Vec<Key3d>,
    epoch: u64,
    active: bool,
}

impl<S: 'static> fmt::Debug for RelicCompositor<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelicCompositor")
            .field("device_key", &self.device_key)
            .field("slot_count", &self.slots.len())
            .field("epoch", &self.epoch)
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl<S: 'static> Default for RelicCompositor<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: 'static> Drop for RelicCompositor<S> {
    fn drop(&mut self) {
        clear_slots_runtime_state(self.slots.keys().copied());
    }
}

struct GpuEncodeCtx<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    encoder: &'a mut wgpu::CommandEncoder,
    surface_format: wgpu::TextureFormat,
    layer_format: wgpu::TextureFormat,
}

impl<S: 'static> RelicCompositor<S> {
    /// Creates a new compositor with [`RelicConfig::default`] (4× MSAA + HDR post-processing on by
    /// default).
    pub fn new() -> Self {
        Self::with_config(RelicConfig::new())
    }

    /// Creates a new compositor with custom [`RelicConfig`].
    pub fn with_config(config: RelicConfig<S>) -> Self {
        let mut pool = ViewportPool::with_formats(config.formats);
        pool.set_default_post_processing(config.default_post_processing);
        pool.set_texture_budget(config.texture_budget);
        pool.set_render_scale(config.render_scale);
        Self {
            config,
            device_key: None,
            pool,
            slots: HashMap::new(),
            mounted_scratch: Vec::new(),
            inputs_scratch: Vec::new(),
            hovered_chain_scratch: Vec::new(),
            epoch: 0,
            active: false,
        }
    }

    /// Read-only access to the underlying [`ViewportPool`].
    #[inline]
    pub fn pool(&self) -> &ViewportPool {
        &self.pool
    }

    /// Mutable access to the underlying [`ViewportPool`].
    #[inline]
    pub fn pool_mut(&mut self) -> &mut ViewportPool {
        &mut self.pool
    }

    /// Installs or replaces the opt-in per-frame pre-warm hook (see [`RelicConfig::on_prewarm`]).
    pub fn set_prewarm_hook(&mut self, hook: impl FnMut(&mut S, &mut RelicFrame<'_>) + 'static) {
        self.config.on_prewarm = Some(Box::new(hook));
    }

    /// Removes any installed pre-warm hook.
    pub fn clear_prewarm_hook(&mut self) {
        self.config.on_prewarm = None;
    }

    /// Returns `true` when an opt-in pre-warm hook is currently installed.
    #[inline]
    pub fn has_prewarm_hook(&self) -> bool {
        self.config.on_prewarm.is_some()
    }

    /// Active [`Camera`] resolved for the retained 3D viewport `viewport_key`, if mounted.
    pub fn slot_camera(&self, viewport_key: impl Into<Key3d>) -> Option<Camera> {
        let slot = lookup_slot_key(&viewport_key.into())?;
        self.slots.get(&slot).map(|s| s.host.camera())
    }

    /// Damped [`SpringCamera`] orbit rig owned by the retained 3D viewport `viewport_key`, if
    /// `.orbit(...)` is active on that slot.
    pub fn slot_orbit_rig(&self, viewport_key: impl Into<Key3d>) -> Option<&SpringCamera> {
        let slot = lookup_slot_key(&viewport_key.into())?;
        self.slots.get(&slot).and_then(|s| s.orbit_rig.as_ref())
    }

    /// Evaluates one frame of Rune UI layout, 3D input routing, damped `.orbit(...)` camera
    /// springs, retained [`SceneHost`] synchronization, and 2D [`crate::scene_anchor`] projections
    /// headlessly on `rt` without requiring a GPU device or window.
    pub fn step_headless(&mut self, rt: &mut Runtime<S>, dt: f32) {
        let clean_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        rt.frame(f64::from(clean_dt));

        self.epoch = self.epoch.wrapping_add(1).max(1);
        let on_tick_ran = if let Some(on_tick) = &mut self.config.on_tick {
            on_tick(&mut rt.state, clean_dt);
            true
        } else {
            false
        };

        let mut mounted = std::mem::take(&mut self.mounted_scratch);
        collect_mounted_slots_into(rt, &mut mounted);
        let outcome =
            self.reconcile_mounted_slots(&mut rt.state, &mounted, clean_dt, on_tick_ran, None);

        let custom_anim = self
            .config
            .is_animating
            .as_ref()
            .is_some_and(|pred| pred(&rt.state));
        self.active = outcome.any_animating || custom_anim;

        if outcome.needs_ui_sync {
            rt.invalidate();
            rt.frame(0.0);
            self.consume_ui_sync_registrations(&mounted);
        } else if self.active && outcome.any_ui_tracks_3d {
            rt.invalidate();
        }
        self.mounted_scratch = mounted;
    }

    fn consume_ui_sync_registrations(&mut self, mounted: &[MountedSlotInfo]) {
        for info in mounted {
            if !is_retained_slot(info.mark) {
                continue;
            }
            let (spec, el_postfx, obs_hover, queries_proj) =
                pull_ui_sync_registration::<S>(info.mark);
            if let Some(slot_state) = self.slots.get_mut(&info.mark) {
                if let Some(spec) = spec {
                    slot_state.apply_spec(spec, el_postfx);
                    slot_state.ui_observes_hover = obs_hover;
                    slot_state.ui_queries_3d_projection = queries_proj;
                } else {
                    slot_state.ui_observes_hover |= obs_hover;
                    slot_state.ui_queries_3d_projection |= queries_proj;
                }
                let effective_orbit = slot_state
                    .spec_orbit
                    .or_else(|| decode_effect_data_orbit(info.data))
                    .or_else(|| slot_state.host.orbit_spec());
                if let Some(target_orbit) = effective_orbit
                    && !slot_state.host.has_explicit_camera()
                    && let Some(rig) = &mut slot_state.orbit_rig
                    && slot_state.authored_orbit != Some(target_orbit)
                {
                    rig.fov_y = target_orbit.fov_y;
                    rig.fly_to(
                        target_orbit.target,
                        target_orbit.yaw,
                        target_orbit.pitch,
                        target_orbit.distance,
                    );
                    slot_state.authored_orbit = Some(target_orbit);
                    self.active |= rig_is_moving(rig);
                }
            }
        }
    }

    fn reconcile_mounted_slots(
        &mut self,
        state: &mut S,
        mounted: &[MountedSlotInfo],
        dt: f32,
        on_tick_ran: bool,
        mut gpu_ctx: Option<GpuEncodeCtx<'_>>,
    ) -> ReconcileOutcome {
        let mut needs_ui_sync = false;
        let mut any_animating = false;
        let headless = rune::is_headless();
        let mut any_ui_tracks_3d = false;
        let current_epoch = self.epoch;
        let mut mounted_retained_count = 0_usize;

        for info in mounted {
            if !is_retained_slot(info.mark) {
                continue;
            }
            mounted_retained_count += 1;
            let pulled = pull_slot_frame_into::<S>(info.mark, &mut self.inputs_scratch);
            let slot_state = self.slots.entry(info.mark).or_default();
            slot_state.last_seen_epoch = current_epoch;

            if let Some(returned_scene) = pulled.returned_scene {
                *slot_state.host.scene_mut() = returned_scene;
            }
            if let Some(spec) = pulled.spec {
                slot_state.apply_spec(spec, pulled.el_postfx_override);
            } else if let Some(el_postfx) = pulled.el_postfx_override {
                slot_state.postfx_override = Some(el_postfx);
            }
            if pulled.view_dirty {
                slot_state.ui_observes_hover = pulled.ui_observes_hover;
                slot_state.ui_queries_3d_projection = pulled.ui_queries_3d_projection;
            } else {
                slot_state.ui_observes_hover |= pulled.ui_observes_hover;
                slot_state.ui_queries_3d_projection |= pulled.ui_queries_3d_projection;
            }

            let [ox, oy, lw, lh] = info.logical_rect;
            let aspect = lw.max(1.0) / lh.max(1.0);
            slot_state.host.set_viewport_size(lw, lh);
            slot_state.host.advance_time(dt);

            let el_orbit = slot_state
                .spec_orbit
                .or_else(|| decode_effect_data_orbit(info.data));

            // 1. First-mount bootstrap: run `.init` ONCE and initial `.sync` ONCE before
            //    dispatching any initial-frame input so Frame-0 anchors and picking work.
            let mut synced_this_frame = false;
            if !slot_state.initialized {
                if let Some(init_fn) = slot_state.init_fn.as_ref() {
                    slot_state.host.init_with(|cx| init_fn(cx));
                }
                if let Some(sync_fn) = slot_state.sync_fn.as_ref() {
                    slot_state.host.sync_with(state, |s, cx| sync_fn(s, cx));
                }
                let initial_orbit = el_orbit.or_else(|| slot_state.host.orbit_spec());
                if let Some(spec) = initial_orbit
                    && !slot_state.host.has_explicit_camera()
                {
                    let rig = make_orbit_rig(spec);
                    slot_state
                        .host
                        .set_camera_override(Some(rig.camera(aspect)));
                    slot_state.orbit_rig = Some(rig);
                    slot_state.authored_orbit = Some(spec);
                }
                slot_state.initialized = true;
                synced_this_frame = true;
                needs_ui_sync = true;
            }

            // 2. Apply queued orbit/pan/zoom gestures and step damped `SpringCamera`.
            let mut has_pointer_events = false;
            for ev in &self.inputs_scratch {
                match *ev {
                    SlotInput::Orbit { dx, dy } => {
                        if let Some(rig) = &mut slot_state.orbit_rig {
                            rig.orbit_by(
                                -dx * DEFAULT_ORBIT_SENSITIVITY,
                                dy * DEFAULT_ORBIT_SENSITIVITY,
                            );
                        }
                    }
                    SlotInput::Pan { dx, dy, viewport_h } => {
                        if let Some(rig) = &mut slot_state.orbit_rig {
                            rig.pan_pixels(dx, dy, viewport_h.max(lh));
                        }
                    }
                    SlotInput::Zoom { factor } => {
                        if let Some(rig) = &mut slot_state.orbit_rig {
                            rig.zoom_by(factor);
                        }
                    }
                    SlotInput::PointerMove { .. }
                    | SlotInput::PointerLeave
                    | SlotInput::Click { .. } => {
                        has_pointer_events = true;
                    }
                }
            }

            let mut camera_override_updated = false;
            if let Some(rig) = &mut slot_state.orbit_rig {
                rig.step(dt);
                slot_state
                    .host
                    .set_camera_override(Some(rig.camera(aspect)));
                camera_override_updated = true;
            }

            // 3. Process pointer events strictly gated by active hover/click observers:
            //    - Zero raycasts on PointerMove when no hover observer is active.
            //    - Trigger `needs_ui_sync` only when hovered target changed or a callback fired.
            let mut state_or_hover_changed = false;
            if has_pointer_events {
                let hover_active = slot_state.host.observes_hover() || slot_state.ui_observes_hover;
                let click_active = slot_state.host.has_click_handlers();
                for &ev in &self.inputs_scratch {
                    match ev {
                        SlotInput::PointerMove { x, y, w, h } => {
                            if hover_active {
                                slot_state.host.set_viewport_size(w, h);
                                let outcome = slot_state.host.dispatch_pointer_move(state, x, y);
                                if outcome.hover_changed || outcome.callback_fired {
                                    state_or_hover_changed = true;
                                    needs_ui_sync = true;
                                }
                            }
                        }
                        SlotInput::PointerLeave => {
                            if slot_state.host.dispatch_pointer_leave(state) {
                                state_or_hover_changed = true;
                                needs_ui_sync = true;
                            }
                        }
                        SlotInput::Click { x, y, w, h } => {
                            if click_active {
                                slot_state.host.set_viewport_size(w, h);
                                let outcome = slot_state.host.dispatch_click(state, x, y);
                                if outcome.callback_fired {
                                    state_or_hover_changed = true;
                                    needs_ui_sync = true;
                                }
                            }
                        }
                        SlotInput::Orbit { .. }
                        | SlotInput::Pan { .. }
                        | SlotInput::Zoom { .. } => {}
                    }
                }
                slot_state.host.set_viewport_size(lw, lh);
            }

            // 4. Run `.sync` ONLY when needed (skipped on pure `.orbit` drag/inertia frames when
            //    no UI rebuild / state mutation occurred and `!uses_continuous_time()`).
            let should_sync = (!synced_this_frame
                && (pulled.view_dirty
                    || state_or_hover_changed
                    || on_tick_ran
                    || slot_state.host.uses_continuous_time()))
                || (synced_this_frame && state_or_hover_changed);
            if should_sync && let Some(sync_fn) = slot_state.sync_fn.as_ref() {
                slot_state.host.sync_with(state, |s, cx| sync_fn(s, cx));
            }

            // 5. Synchronize orbit rig if `.orbit(...)` was added, updated, or removed.
            let effective_orbit = el_orbit.or_else(|| slot_state.host.orbit_spec());
            match effective_orbit {
                Some(spec) if !slot_state.host.has_explicit_camera() => {
                    match &mut slot_state.orbit_rig {
                        None => {
                            let rig = make_orbit_rig(spec);
                            slot_state
                                .host
                                .set_camera_override(Some(rig.camera(aspect)));
                            slot_state.orbit_rig = Some(rig);
                            slot_state.authored_orbit = Some(spec);
                        }
                        Some(rig) => {
                            let orbit_changed = slot_state.authored_orbit != Some(spec);
                            if orbit_changed {
                                rig.fov_y = spec.fov_y;
                                rig.fly_to(spec.target, spec.yaw, spec.pitch, spec.distance);
                                slot_state.authored_orbit = Some(spec);
                            }
                            if orbit_changed || !camera_override_updated {
                                slot_state
                                    .host
                                    .set_camera_override(Some(rig.camera(aspect)));
                            }
                        }
                    }
                }
                _ => {
                    slot_state.orbit_rig = None;
                    slot_state.authored_orbit = None;
                    slot_state.host.set_camera_override(None);
                }
            }

            let slot_moving = slot_state.host.uses_continuous_time()
                || slot_state.orbit_rig.as_ref().is_some_and(rig_is_moving);
            any_animating |= slot_moving;
            if slot_moving && slot_state.ui_queries_3d_projection {
                any_ui_tracks_3d = true;
            }

            // 6. Encode 3D frame on GPU.
            let mut recorded_stats = None;
            if let Some(gpu) = &mut gpu_ctx {
                match slot_state.postfx_override {
                    Some(ov) => self.pool.set_slot_post_processing(info.mark, ov),
                    None => self.pool.clear_slot_post_processing_override(info.mark),
                }
                let camera = slot_state.host.camera();
                // A headless capture is one frame: converge temporal anti-aliasing first.
                if headless {
                    self.pool.settle_slot_taa(
                        info.mark,
                        gpu.device,
                        gpu.queue,
                        slot_state.host.scene(),
                        &camera,
                        info.pixel_size,
                        gpu.surface_format,
                    );
                }
                self.pool.encode_slot(
                    info.mark,
                    gpu.device,
                    gpu.queue,
                    gpu.encoder,
                    slot_state.host.scene(),
                    &camera,
                    info.pixel_size,
                    gpu.surface_format,
                );
                if gpu.layer_format != gpu.surface_format {
                    self.pool
                        .prepare_slot_blit(info.mark, gpu.device, gpu.layer_format);
                }
                any_animating |= taa_wants_frames(&self.pool, info.mark, headless);
                recorded_stats = self.pool.slot_stats(info.mark);
            }

            // 7. Zero-copy publish of lent `Scene` (including native `Key3d <-> NodeId` table!).
            let camera = slot_state.host.camera();
            if slot_state.ui_queries_3d_projection {
                let vp_cols = camera.view_proj().to_cols_array();
                let rect_now = [ox, oy, lw, lh];
                let projection_changed = slot_state.last_published_vp.is_none_or(|prev| {
                    prev.iter()
                        .zip(vp_cols.iter())
                        .any(|(a, b)| (a - b).abs() > 1e-6)
                }) || slot_state.last_published_rect.is_none_or(|prev| {
                    prev.iter()
                        .zip(rect_now.iter())
                        .any(|(a, b)| (a - b).abs() > 0.25)
                });
                slot_state.last_published_vp = Some(vp_cols);
                slot_state.last_published_rect = Some(rect_now);

                let on_tick_moved = should_sync
                    && on_tick_ran
                    && self
                        .config
                        .is_animating
                        .as_ref()
                        .is_none_or(|pred| pred(state));
                if projection_changed || slot_moving || on_tick_moved {
                    needs_ui_sync = true;
                }
            } else {
                slot_state.last_published_vp = None;
                slot_state.last_published_rect = None;
            }

            let hovered_any = slot_state.host.hovered_node().is_some();
            let host_observes_hover = slot_state.host.observes_hover();
            let hovered_slice: &[Key3d] = if hovered_any {
                self.hovered_chain_scratch.clear();
                self.hovered_chain_scratch
                    .extend_from_slice(slot_state.host.hovered_chain());
                &self.hovered_chain_scratch
            } else {
                &[]
            };
            publish_slot_snapshot(
                info.mark,
                slot_state.host.scene_mut(),
                camera,
                Vec2::new(ox, oy),
                Vec2::new(lw, lh),
                hovered_any,
                host_observes_hover,
                hovered_slice,
                recorded_stats,
            );
        }

        // Evict long-unmounted retained slot hosts and prune them from the mailbox.
        // Skip the scan in the steady-state case where every tracked slot is mounted this frame.
        if self.slots.len() > mounted_retained_count {
            let mut evicted_marks = Vec::new();
            self.slots.retain(|&mark, s| {
                let keep =
                    current_epoch.saturating_sub(s.last_seen_epoch) <= IDLE_SLOT_EVICT_FRAMES;
                if !keep {
                    evicted_marks.push(mark);
                }
                keep
            });
            if !evicted_marks.is_empty() {
                prune_evicted_slots(evicted_marks);
            }
        }

        ReconcileOutcome {
            needs_ui_sync,
            any_animating,
            any_ui_tracks_3d,
        }
    }
    /// Reconciles mounted retained 3D slots, encodes their offscreen GPU passes (preparing both
    /// `f.format` and `f.ui.layer_format()` for blitting), runs [`RelicConfig::on_frame`], evicts
    /// idle slot targets, and performs any required Frame-0 UI sync without running Rune's final
    /// `f.ui.prepare` / `f.ui.draw_with` pass.
    ///
    /// Use this when composing `RelicCompositor` alongside another custom compositor inside a
    /// single shared `f.ui.draw_with` pass (blitting retained slots via [`Self::pool`]).
    pub fn prepare_frame(&mut self, f: &mut Frame<'_, S>) {
        if self.device_key != Some(f.device_key()) {
            self.device_key = Some(f.device_key());
            self.pool.release_gpu();
            if let Some(on_release) = &mut self.config.on_release_gpu {
                on_release();
            }
        }

        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.pool.begin_frame();

        let dt = (f.dt as f32).max(0.0);
        let scale = f.rt.env().scale.max(1.0);

        let on_tick_ran = if let Some(on_tick) = &mut self.config.on_tick {
            on_tick(&mut f.rt.state, dt);
            true
        } else {
            false
        };

        let layer_format = f.ui.layer_format();
        let mut mounted = std::mem::take(&mut self.mounted_scratch);
        collect_mounted_slots_into(f.rt, &mut mounted);
        let outcome = self.reconcile_mounted_slots(
            &mut f.rt.state,
            &mounted,
            dt,
            on_tick_ran,
            Some(GpuEncodeCtx {
                device: f.device,
                queue: f.queue,
                encoder: f.encoder,
                surface_format: f.format,
                layer_format,
            }),
        );

        let mut frame_hook_animating = false;
        let mut frame_hook_invalidate_ui = false;
        if let Some(on_frame) = &mut self.config.on_frame {
            let mut rframe = RelicFrame {
                dt,
                scale,
                device: f.device,
                queue: f.queue,
                encoder: f.encoder,
                surface_format: f.format,
                layer_format,
                pool: &mut self.pool,
                mounted_slots: &mounted,
                animating: false,
                invalidate_ui: false,
            };
            on_frame(&mut f.rt.state, &mut rframe);
            frame_hook_animating |= rframe.animating;
            frame_hook_invalidate_ui |= rframe.invalidate_ui;
        }
        if let Some(on_prewarm) = &mut self.config.on_prewarm {
            let mut rframe = RelicFrame {
                dt,
                scale,
                device: f.device,
                queue: f.queue,
                encoder: f.encoder,
                surface_format: f.format,
                layer_format,
                pool: &mut self.pool,
                mounted_slots: &mounted,
                animating: false,
                invalidate_ui: false,
            };
            on_prewarm(&mut f.rt.state, &mut rframe);
            frame_hook_animating |= rframe.animating;
            frame_hook_invalidate_ui |= rframe.invalidate_ui;
        }

        self.pool.evict_unused(IDLE_SLOT_EVICT_FRAMES);

        let pred_animating = self
            .config
            .is_animating
            .as_ref()
            .is_some_and(|pred| pred(&f.rt.state));
        self.active = outcome.any_animating || frame_hook_animating || pred_animating;

        if outcome.needs_ui_sync {
            f.rt.invalidate();
            f.rt.frame(0.0);
            self.consume_ui_sync_registrations(&mounted);
        } else if frame_hook_invalidate_ui || (self.active && outcome.any_ui_tracks_3d) {
            f.rt.invalidate();
        }
        self.mounted_scratch = mounted;
    }
}

impl<S: 'static> Compositor<S> for RelicCompositor<S> {
    fn features(&self) -> wgpu::Features {
        self.config.features
    }

    fn render(&mut self, f: &mut Frame<'_, S>) {
        self.prepare_frame(f);

        let (device, queue, clear) = (f.device, f.queue, f.rt.clear_color());
        f.ui.set_fade_stops(f.rt.fade_stops());
        f.ui.prepare(device, queue, &mut f.rt.text.atlas, &f.rt.instances, f.size);
        let pool = &self.pool;
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            let [x, y, w, h] = site.instance.rect;
            let _ = pool.blit_slot(
                site.mark,
                queue,
                pass,
                [x - site.origin[0], y - site.origin[1], w, h],
                [site.size[0] as f32, site.size[1] as f32],
                site.format,
                site.srgb_blend,
            );
        });
    }

    fn release_gpu(&mut self) {
        self.device_key = None;
        self.pool.release_gpu();
        if let Some(on_release) = &mut self.config.on_release_gpu {
            on_release();
        }
    }

    fn animating(&self) -> bool {
        self.active
    }
}

/// Convenience helper advancing a standalone [`RelicCompositor`] by one headless frame (`dt`
/// seconds) against `rt`.
///
/// For multi-frame tests that assert stateful hover transitions or cumulative damped
/// [`SpringCamera`] orbit motion across frames, retain a [`RelicCompositor::new`] instance and call
/// [`RelicCompositor::step_headless`] repeatedly.
pub fn eval_relic_frame<S: 'static>(rt: &mut Runtime<S>, dt: f32) {
    let mut comp = RelicCompositor::<S>::new();
    comp.step_headless(rt, dt);
}

/// Extension trait upgrading any [`rune::App<S>`] with zero-copy multi-slot Relic 3D rendering via
/// `.with_relic()` or `.with_relic_config(...)`, plus zero-GPU [`RelicCompositor`] unit-test
/// harnesses.
pub trait RelicAppExt<S: 'static> {
    /// Attaches [`RelicCompositor::new`] (`4×` MSAA + HDR Bloom, SSAO, Tone Mapping, and FXAA on by
    /// default) without wrapping [`rune::App`], preserving native `on_key`, `scenes`, `.args(...)`,
    /// and `--snap` support.
    #[must_use]
    fn with_relic(self) -> App<S>;

    /// Attaches [`RelicCompositor::with_config`] for custom [`PostProcessConfig`], simulation tick
    /// hooks, or hybrid retained/compute [`RelicFrame`] passes.
    #[must_use]
    fn with_relic_config(self, config: RelicConfig<S>) -> App<S>;

    /// Builds a zero-GPU `(Runtime<S>, RelicCompositor<S>)` test harness via
    /// [`App::headless_runtime`] so unit tests can drive pointer, keyboard, damped `.orbit(...)`
    /// camera springs, retained [`SceneHost`] synchronization, and 2D [`crate::scene_anchor`] pins
    /// via [`RelicCompositor::step_headless`].
    #[must_use]
    fn headless_relic_runtime(self, size: (f32, f32), env: Env)
    -> (Runtime<S>, RelicCompositor<S>);

    /// Like [`Self::headless_relic_runtime`], configuring the companion [`RelicCompositor`] with
    /// `config` (for example [`RelicConfig::on_tick`] or [`RelicConfig::is_animating`]).
    #[must_use]
    fn headless_relic_runtime_with_config(
        self,
        size: (f32, f32),
        env: Env,
        config: RelicConfig<S>,
    ) -> (Runtime<S>, RelicCompositor<S>);
}

impl<S: 'static> RelicAppExt<S> for App<S> {
    #[inline]
    fn with_relic(self) -> App<S> {
        self.compositor(RelicCompositor::<S>::new())
    }

    #[inline]
    fn with_relic_config(self, config: RelicConfig<S>) -> App<S> {
        self.compositor(RelicCompositor::with_config(config))
    }

    #[inline]
    fn headless_relic_runtime(
        self,
        size: (f32, f32),
        env: Env,
    ) -> (Runtime<S>, RelicCompositor<S>) {
        (
            self.headless_runtime(size, env),
            RelicCompositor::<S>::new(),
        )
    }

    #[inline]
    fn headless_relic_runtime_with_config(
        self,
        size: (f32, f32),
        env: Env,
        config: RelicConfig<S>,
    ) -> (Runtime<S>, RelicCompositor<S>) {
        (
            self.headless_runtime(size, env),
            RelicCompositor::with_config(config),
        )
    }
}
