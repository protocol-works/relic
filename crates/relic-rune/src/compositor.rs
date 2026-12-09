//! Modifier trait ([`RelicAppExt`]), configuration ([`RelicConfig`]), frame context
//! ([`RelicFrame`]), and multi-slot Rune GPU compositor ([`RelicCompositor`]).

use std::collections::HashMap;
use std::fmt;

use relic::prelude::{
    Camera, Key3d, OrbitSpec, OutlineConfig, PostProcessConfig, RenderStats, Renderer, Scene,
    SceneReconciler, SpringCamera, TargetFormats, Vec2, Vec3, ViewportPool, wgpu,
};
use rune::compose::{Compositor, DeviceKey, Frame};
use rune::{App, Env, Runtime};

use crate::elements::DEFAULT_ORBIT_SENSITIVITY;
use crate::mailbox::{
    SceneBuildFn, SlotInput, clear_slots_runtime_state, is_declarative_slot, lookup_slot_key,
    publish_slot_snapshot, pull_slot_frame,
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
    pub(crate) features: wgpu::Features,
    pub(crate) on_tick: Option<TickCallback<S>>,
    pub(crate) is_animating: Option<AnimatingPred<S>>,
    pub(crate) on_frame: Option<FrameHook<S>>,
    pub(crate) on_release_gpu: Option<ReleaseGpuHook>,
}

impl<S: 'static> fmt::Debug for RelicConfig<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelicConfig")
            .field("formats", &self.formats)
            .field("default_post_processing", &self.default_post_processing)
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
    /// [`PostProcessConfig::default`] (including gold selection outlines for `.outlined(true)`
    /// nodes), and `wgpu::Features::empty()`.
    pub fn new() -> Self {
        let mut post = PostProcessConfig::default();
        post.outline = OutlineConfig::gold(2.5);
        Self {
            formats: TargetFormats::default(),
            default_post_processing: Some(post),
            features: wgpu::Features::empty(),
            on_tick: None,
            is_animating: None,
            on_frame: None,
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

    /// Requests optional `wgpu::Features` when supported by the host adapter (`empty()` by default).
    #[must_use]
    pub fn features(mut self, features: wgpu::Features) -> Self {
        self.features = features;
        self
    }

    /// Registers a per-frame simulation callback `(state, dt_seconds)` invoked before 3D slots are
    /// reconciled and encoded.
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

fn collect_mounted_slots<S: 'static>(rt: &Runtime<S>) -> Vec<MountedSlotInfo> {
    rt.effect_slots()
        .filter_map(|slot| {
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
        })
        .collect()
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
    pool: &'a mut ViewportPool,
    mounted_slots: &'a [MountedSlotInfo],
    animating: bool,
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

    /// Mutable access to the underlying multi-slot [`ViewportPool`].
    #[inline]
    pub fn pool_mut(&mut self) -> &mut ViewportPool {
        self.pool
    }

    /// Marks the compositor as actively animating for this frame so Rune keeps its display link
    /// running.
    #[inline]
    pub fn set_animating(&mut self, animating: bool) {
        self.animating |= animating;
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
        let px_size = self.slot_pixel_size(slot)?;
        self.pool.set_slot_post_processing(slot, postfx);
        self.pool.encode_slot_with_custom_draws(
            slot,
            self.device,
            self.queue,
            self.encoder,
            scene,
            camera,
            px_size,
            self.surface_format,
            custom_draws,
        );
        self.pool.slot_stats(slot)
    }
}

struct DeclarativeSlotState<S: 'static> {
    reconciler: SceneReconciler<S>,
    builder: Option<SceneBuildFn<S>>,
    orbit_rig: Option<SpringCamera>,
    authored_orbit: Option<OrbitSpec>,
    postfx_override: Option<Option<PostProcessConfig>>,
    has_reconciled: bool,
    last_seen_epoch: u64,
}

impl<S: 'static> Default for DeclarativeSlotState<S> {
    fn default() -> Self {
        Self {
            reconciler: SceneReconciler::new(),
            builder: None,
            orbit_rig: None,
            authored_orbit: None,
            postfx_override: None,
            has_reconciled: false,
            last_seen_epoch: 0,
        }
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

/// Multi-slot Relic 3D compositor implementing [`rune::compose::Compositor<S>`].
///
/// Automatically discovers declarative [`.with_scene3d(...)`](crate::RelicElExt::with_scene3d) and
/// [`canvas3d`](crate::canvas3d) elements each frame, drives damped per-slot [`SpringCamera`] orbit
/// controls and [`SceneReconciler`] pointer callbacks, encodes offscreen 4× MSAA + HDR
/// [`ViewportPool`] passes, and blits them into Rune's painter stream.
pub struct RelicCompositor<S: 'static> {
    config: RelicConfig<S>,
    device_key: Option<DeviceKey>,
    pool: ViewportPool,
    slots: HashMap<u32, DeclarativeSlotState<S>>,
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
        Self {
            config,
            device_key: None,
            pool,
            slots: HashMap::new(),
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

    /// Active [`Camera`] resolved for the declarative 3D viewport `viewport_key`, if mounted.
    pub fn slot_camera(&self, viewport_key: impl Into<Key3d>) -> Option<Camera> {
        let slot = lookup_slot_key(&viewport_key.into())?;
        self.slots.get(&slot).map(|s| s.reconciler.camera())
    }

    /// Damped [`SpringCamera`] orbit rig owned by the declarative 3D viewport `viewport_key`, if
    /// `.orbit(...)` is active on that slot.
    pub fn slot_orbit_rig(&self, viewport_key: impl Into<Key3d>) -> Option<&SpringCamera> {
        let slot = lookup_slot_key(&viewport_key.into())?;
        self.slots.get(&slot).and_then(|s| s.orbit_rig.as_ref())
    }

    /// Evaluates one frame of Rune UI layout, 3D input routing, damped `.orbit(...)` camera
    /// springs, declarative [`relic::prelude::SceneView`] reconciliation, and 2D
    /// [`crate::scene_anchor`] projections headlessly on `rt` without requiring a GPU device or
    /// window.
    pub fn step_headless(&mut self, rt: &mut Runtime<S>, dt: f32) {
        let clean_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        rt.frame(f64::from(clean_dt));

        self.epoch = self.epoch.wrapping_add(1).max(1);
        if let Some(on_tick) = &mut self.config.on_tick {
            on_tick(&mut rt.state, clean_dt);
        }

        let mounted = collect_mounted_slots(rt);
        let (needs_ui_sync, slots_animating) =
            self.reconcile_mounted_slots(&mut rt.state, &mounted, clean_dt, None);

        let custom_anim = self
            .config
            .is_animating
            .as_ref()
            .is_some_and(|pred| pred(&rt.state));
        self.active = slots_animating || custom_anim;

        if needs_ui_sync {
            rt.invalidate();
            rt.frame(0.0);
        } else if self.active {
            rt.invalidate();
        }
    }

    fn reconcile_mounted_slots(
        &mut self,
        state: &mut S,
        mounted: &[MountedSlotInfo],
        dt: f32,
        mut gpu_ctx: Option<GpuEncodeCtx<'_>>,
    ) -> (bool, bool) {
        let mut needs_ui_sync = false;
        let mut any_animating = false;
        let current_epoch = self.epoch;

        for info in mounted {
            if !is_declarative_slot(info.mark) {
                continue;
            }
            let pulled = pull_slot_frame::<S>(info.mark);
            let slot_state = self.slots.entry(info.mark).or_default();
            slot_state.last_seen_epoch = current_epoch;

            if let Some(returned_scene) = pulled.returned_scene {
                *slot_state.reconciler.scene_mut() = returned_scene;
            }
            if let Some(new_builder) = pulled.builder {
                slot_state.builder = Some(new_builder);
            }
            if let Some(postfx_ov) = pulled.postfx_override {
                slot_state.postfx_override = Some(postfx_ov);
            }

            let Some(builder) = slot_state.builder.as_ref() else {
                continue;
            };

            let [ox, oy, lw, lh] = info.logical_rect;
            let aspect = lw.max(1.0) / lh.max(1.0);
            slot_state.reconciler.set_viewport_size(lw, lh);
            slot_state.reconciler.advance_time(dt);

            let el_orbit = pulled
                .canvas_orbit
                .or_else(|| decode_effect_data_orbit(info.data));

            // First-mount bootstrap so 3D meshes and authored `.orbit(...)` exist before dispatching
            // any initial-frame click/hover input and so Frame-0 2D `scene_anchor` pins mount immediately.
            if !slot_state.has_reconciled {
                slot_state
                    .reconciler
                    .reconcile_with(state, |s, cx| builder(s, cx));
                let initial_orbit = el_orbit.or_else(|| slot_state.reconciler.orbit_spec());
                if let Some(spec) = initial_orbit
                    && !slot_state.reconciler.has_explicit_camera()
                {
                    let rig = make_orbit_rig(spec);
                    slot_state
                        .reconciler
                        .set_camera_override(Some(rig.camera(aspect)));
                    slot_state.orbit_rig = Some(rig);
                    slot_state.authored_orbit = Some(spec);
                }
                slot_state.has_reconciled = true;
                needs_ui_sync = true;
            }

            // Apply queued orbit/pan/zoom gestures before stepping the SpringCamera for this frame.
            let mut had_pointer_events = false;
            for ev in &pulled.inputs {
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
                        had_pointer_events = true;
                    }
                }
            }

            if let Some(rig) = &mut slot_state.orbit_rig {
                rig.step(dt);
                slot_state
                    .reconciler
                    .set_camera_override(Some(rig.camera(aspect)));
            }

            if had_pointer_events {
                for ev in pulled.inputs {
                    match ev {
                        SlotInput::PointerMove { x, y, w, h } => {
                            slot_state.reconciler.set_viewport_size(w, h);
                            slot_state.reconciler.pointer_move(state, x, y);
                        }
                        SlotInput::PointerLeave => {
                            slot_state.reconciler.pointer_leave(state);
                        }
                        SlotInput::Click { x, y, w, h } => {
                            slot_state.reconciler.set_viewport_size(w, h);
                            slot_state.reconciler.click(state, x, y);
                        }
                        SlotInput::Orbit { .. }
                        | SlotInput::Pan { .. }
                        | SlotInput::Zoom { .. } => {}
                    }
                }
                slot_state.reconciler.set_viewport_size(lw, lh);
                needs_ui_sync = true;
            }

            // Reconcile the latest `SceneView<S>` against current `state`.
            let Some(builder) = slot_state.builder.as_ref() else {
                continue;
            };
            slot_state
                .reconciler
                .reconcile_with(state, |s, cx| builder(s, cx));

            // Synchronize orbit rig if `.orbit(...)` was added, updated, or removed.
            let effective_orbit = el_orbit.or_else(|| slot_state.reconciler.orbit_spec());
            match effective_orbit {
                Some(spec) if !slot_state.reconciler.has_explicit_camera() => {
                    match &mut slot_state.orbit_rig {
                        None => {
                            let rig = make_orbit_rig(spec);
                            slot_state
                                .reconciler
                                .set_camera_override(Some(rig.camera(aspect)));
                            slot_state.orbit_rig = Some(rig);
                            slot_state.authored_orbit = Some(spec);
                        }
                        Some(rig) => {
                            if slot_state.authored_orbit != Some(spec) {
                                rig.fov_y = spec.fov_y;
                                rig.fly_to(spec.target, spec.yaw, spec.pitch, spec.distance);
                                slot_state.authored_orbit = Some(spec);
                            }
                            slot_state
                                .reconciler
                                .set_camera_override(Some(rig.camera(aspect)));
                        }
                    }
                }
                _ => {
                    slot_state.orbit_rig = None;
                    slot_state.authored_orbit = None;
                    slot_state.reconciler.set_camera_override(None);
                }
            }

            let slot_moving = slot_state.reconciler.uses_continuous_time()
                || slot_state.orbit_rig.as_ref().is_some_and(rig_is_moving);
            any_animating |= slot_moving;

            let mut recorded_stats = None;
            if let Some(gpu) = &mut gpu_ctx {
                match slot_state.postfx_override {
                    Some(ov) => self.pool.set_slot_post_processing(info.mark, ov),
                    None => self.pool.clear_slot_post_processing_override(info.mark),
                }
                let camera = slot_state.reconciler.camera();
                self.pool.encode_slot(
                    info.mark,
                    gpu.device,
                    gpu.queue,
                    gpu.encoder,
                    slot_state.reconciler.scene(),
                    &camera,
                    info.pixel_size,
                    gpu.surface_format,
                );
                recorded_stats = self.pool.slot_stats(info.mark);
            }

            let camera = slot_state.reconciler.camera();
            let key_map = slot_state.reconciler.key_map().clone();
            let hovered_chain = slot_state.reconciler.hovered_chain().to_vec();
            publish_slot_snapshot(
                info.mark,
                slot_state.reconciler.scene_mut(),
                camera,
                Vec2::new(ox, oy),
                Vec2::new(lw, lh),
                key_map,
                hovered_chain,
                recorded_stats,
            );
        }

        // Evict long-unmounted declarative slot reconcilers.
        let mut evicted_marks = Vec::new();
        self.slots.retain(|&mark, s| {
            let keep = current_epoch.saturating_sub(s.last_seen_epoch) <= IDLE_SLOT_EVICT_FRAMES;
            if !keep {
                evicted_marks.push(mark);
            }
            keep
        });
        if !evicted_marks.is_empty() {
            clear_slots_runtime_state(evicted_marks);
        }

        (needs_ui_sync, any_animating)
    }
}

impl<S: 'static> Compositor<S> for RelicCompositor<S> {
    fn features(&self) -> wgpu::Features {
        self.config.features
    }

    fn render(&mut self, f: &mut Frame<'_, S>) {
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
        let scale = f.rt.env.scale.max(1.0);

        if let Some(on_tick) = &mut self.config.on_tick {
            on_tick(&mut f.rt.state, dt);
        }

        let mounted = collect_mounted_slots(f.rt);
        let (needs_ui_sync, slots_animating) = self.reconcile_mounted_slots(
            &mut f.rt.state,
            &mounted,
            dt,
            Some(GpuEncodeCtx {
                device: f.device,
                queue: f.queue,
                encoder: f.encoder,
                surface_format: f.format,
            }),
        );

        let mut frame_hook_animating = false;
        if let Some(on_frame) = &mut self.config.on_frame {
            let mut rframe = RelicFrame {
                dt,
                scale,
                device: f.device,
                queue: f.queue,
                encoder: f.encoder,
                surface_format: f.format,
                pool: &mut self.pool,
                mounted_slots: &mounted,
                animating: false,
            };
            on_frame(&mut f.rt.state, &mut rframe);
            frame_hook_animating = rframe.animating;
        }

        self.pool.evict_unused(IDLE_SLOT_EVICT_FRAMES);

        let pred_animating = self
            .config
            .is_animating
            .as_ref()
            .is_some_and(|pred| pred(&f.rt.state));
        self.active = slots_animating || frame_hook_animating || pred_animating;

        if needs_ui_sync {
            f.rt.invalidate();
            f.rt.frame(0.0);
        } else if self.active {
            f.rt.invalidate();
        }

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
/// For multi-frame tests that assert stateful hover enter/leave transitions or cumulative damped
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
    /// camera springs, declarative [`relic::prelude::SceneView`] reconciliation, and 2D
    /// [`crate::scene_anchor`] pins via [`RelicCompositor::step_headless`].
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
