//! Modifier trait ([`RelicAppExt`]), configuration ([`RelicConfig`]), frame context
//! ([`RelicFrame`]), and multi-slot Rune GPU compositor ([`RelicCompositor`]).

mod config;
mod frame;
mod reconcile;
#[cfg(feature = "xr")]
mod xr;

use std::collections::HashMap;
use std::fmt;

use relic::prelude::{Camera, Key3d, SpringCamera, ViewportPool, wgpu};
use rune::compose::{Compositor, DeviceKey, Frame};
use rune::{App, Env, Runtime};

use crate::mailbox::{
    SlotInput, clear_slots_runtime_state, is_retained_slot, lookup_slot_key,
    pull_ui_sync_registration,
};

pub use config::RelicConfig;
pub use frame::RelicFrame;
#[cfg(any(test, feature = "xr"))]
pub(crate) use frame::taa_wants_frames;

use frame::{MountedSlotInfo, collect_mounted_slots_into};
use reconcile::{GpuEncodeCtx, RetainedSlotState, decode_effect_data_orbit, rig_is_moving};

/// Idle frame eviction horizon for unmounted GPU viewport slots (`~2` seconds at `60 FPS`).
const IDLE_SLOT_EVICT_FRAMES: u64 = 120;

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
        pool.set_bindless_opaque(config.bindless_opaque);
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

    /// Latest [`crate::SlotPerfSnapshot`] recorded for the retained 3D viewport `viewport_key`, if
    /// mounted.
    pub fn slot_perf(&self, viewport_key: impl Into<Key3d>) -> Option<crate::SlotPerfSnapshot> {
        let slot = lookup_slot_key(&viewport_key.into())?;
        self.slots.get(&slot).map(|s| s.perf)
    }

    /// Evaluates one frame of Rune UI layout, 3D input routing, damped `.orbit(...)` camera
    /// springs, retained [`relic::prelude::SceneHost`] synchronization, and 2D
    /// [`crate::scene_anchor`] projections headlessly on `rt` without requiring a GPU device or
    /// window.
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

        let (mut frame_hook_animating, mut frame_hook_invalidate_ui, mut frame_hook_sync_now) =
            (false, false, false);
        for hook in [
            self.config.on_frame.as_mut(),
            self.config.on_prewarm.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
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
                invalidate_ui_now: false,
            };
            hook(&mut f.rt.state, &mut rframe);
            frame_hook_animating |= rframe.animating;
            frame_hook_invalidate_ui |= rframe.invalidate_ui;
            frame_hook_sync_now |= rframe.invalidate_ui_now;
        }

        self.pool.evict_unused(IDLE_SLOT_EVICT_FRAMES);

        let pred_animating = self
            .config
            .is_animating
            .as_ref()
            .is_some_and(|pred| pred(&f.rt.state));
        self.active = outcome.any_animating || frame_hook_animating || pred_animating;

        if outcome.needs_ui_sync
            || frame_hook_sync_now
            || (rune::is_headless() && frame_hook_invalidate_ui)
        {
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

    /// Attaches [`RelicCompositor::with_config`] for custom [`relic::prelude::PostProcessConfig`],
    /// simulation tick hooks, or hybrid retained/compute [`RelicFrame`] passes.
    #[must_use]
    fn with_relic_config(self, config: RelicConfig<S>) -> App<S>;

    /// Builds a zero-GPU `(Runtime<S>, RelicCompositor<S>)` test harness via
    /// [`App::headless_runtime`] so unit tests can drive pointer, keyboard, damped `.orbit(...)`
    /// camera springs, retained [`relic::prelude::SceneHost`] synchronization, and 2D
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
