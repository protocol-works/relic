//! Retained 3D slot state, per-frame reconciliation, orbit/pointer input routing, and idle slot
//! eviction for [`super::RelicCompositor`].

use relic::prelude::{
    Camera, Key3d, OrbitSpec, PostProcessConfig, SceneHost, SpringCamera, Vec2, Vec3, ViewportPool,
    wgpu,
};

use super::frame::{MountedSlotInfo, taa_wants_frames};
use super::{IDLE_SLOT_EVICT_FRAMES, RelicCompositor};
use crate::elements::DEFAULT_ORBIT_SENSITIVITY;
use crate::mailbox::{
    PulledSlotFrame, SceneInitFn, SceneSlotSpec, SceneSyncFn, SlotInput, is_retained_slot,
    prune_evicted_slots, publish_slot_snapshot, pull_slot_frame_into,
};
use crate::perf::{GpuTimingMode, SlotPerfSnapshot, apply_viewport_gpu_timing_mode};

pub(super) struct RetainedSlotState<S: 'static> {
    pub(super) host: SceneHost<S>,
    pub(super) init_fn: Option<SceneInitFn>,
    pub(super) sync_fn: Option<SceneSyncFn<S>>,
    pub(super) orbit_rig: Option<SpringCamera>,
    pub(super) authored_orbit: Option<OrbitSpec>,
    pub(super) spec_orbit: Option<OrbitSpec>,
    pub(super) postfx_override: Option<Option<PostProcessConfig>>,
    pub(super) ui_observes_hover: bool,
    pub(super) ui_queries_3d_projection: bool,
    pub(super) gpu_timing_mode: GpuTimingMode,
    pub(super) perf: SlotPerfSnapshot,
    pub(super) last_published_vp: Option<[f32; 16]>,
    pub(super) last_published_rect: Option<[f32; 4]>,
    pub(super) initialized: bool,
    pub(super) last_seen_epoch: u64,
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
            gpu_timing_mode: GpuTimingMode::Off,
            perf: SlotPerfSnapshot::default(),
            last_published_vp: None,
            last_published_rect: None,
            initialized: false,
            last_seen_epoch: 0,
        }
    }
}

impl<S: 'static> RetainedSlotState<S> {
    pub(super) fn apply_spec(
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

    fn apply_pulled_frame(&mut self, pulled: PulledSlotFrame<S>) {
        if let Some(returned_scene) = pulled.returned_scene {
            *self.host.scene_mut() = returned_scene;
        }
        if let Some(spec) = pulled.spec {
            self.apply_spec(spec, pulled.el_postfx_override);
        } else if let Some(el_postfx) = pulled.el_postfx_override {
            self.postfx_override = Some(el_postfx);
        }
        if pulled.view_dirty {
            self.ui_observes_hover = pulled.ui_observes_hover;
            self.ui_queries_3d_projection = pulled.ui_queries_3d_projection;
        } else {
            self.ui_observes_hover |= pulled.ui_observes_hover;
            self.ui_queries_3d_projection |= pulled.ui_queries_3d_projection;
        }
        self.gpu_timing_mode = pulled.gpu_timing_mode;
    }

    /// Runs `.init` and initial `.sync` once on first mount so Frame-0 anchors and picking work.
    fn bootstrap_if_needed(
        &mut self,
        state: &mut S,
        el_orbit: Option<OrbitSpec>,
        aspect: f32,
    ) -> bool {
        if self.initialized {
            return false;
        }
        if let Some(init_fn) = self.init_fn.as_ref() {
            self.host.init_with(|cx| init_fn(cx));
        }
        if let Some(sync_fn) = self.sync_fn.as_ref() {
            self.host.sync_with(state, |s, cx| sync_fn(s, cx));
        }
        let initial_orbit = el_orbit.or_else(|| self.host.orbit_spec());
        if let Some(spec) = initial_orbit
            && !self.host.has_explicit_camera()
        {
            let rig = make_orbit_rig(spec);
            self.host.set_camera_override(Some(rig.camera(aspect)));
            self.orbit_rig = Some(rig);
            self.authored_orbit = Some(spec);
        }
        self.initialized = true;
        true
    }

    /// Applies queued orbit/pan/zoom gestures and steps the damped [`SpringCamera`].
    /// Returns `(has_pointer_events, camera_override_updated)`.
    fn apply_orbit_inputs(
        &mut self,
        inputs: &[SlotInput],
        dt: f32,
        lh: f32,
        aspect: f32,
    ) -> (bool, bool) {
        let mut has_pointer_events = false;
        for ev in inputs {
            match *ev {
                SlotInput::Orbit { dx, dy } => {
                    if let Some(rig) = &mut self.orbit_rig {
                        rig.orbit_by(
                            -dx * DEFAULT_ORBIT_SENSITIVITY,
                            dy * DEFAULT_ORBIT_SENSITIVITY,
                        );
                    }
                }
                SlotInput::Pan { dx, dy, viewport_h } => {
                    if let Some(rig) = &mut self.orbit_rig {
                        rig.pan_pixels(dx, dy, viewport_h.max(lh));
                    }
                }
                SlotInput::Zoom { factor } => {
                    if let Some(rig) = &mut self.orbit_rig {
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
        if let Some(rig) = &mut self.orbit_rig {
            rig.step(dt);
            self.host.set_camera_override(Some(rig.camera(aspect)));
            camera_override_updated = true;
        }
        (has_pointer_events, camera_override_updated)
    }

    /// Dispatches pointer move/leave/click events gated by active hover/click observers.
    /// Zero raycasts occur on `PointerMove` when no hover observer is active.
    fn dispatch_pointer_events(
        &mut self,
        state: &mut S,
        inputs: &[SlotInput],
        lw: f32,
        lh: f32,
    ) -> bool {
        let hover_active = self.host.observes_hover() || self.ui_observes_hover;
        let click_active = self.host.has_click_handlers();
        let mut changed = false;
        for &ev in inputs {
            match ev {
                SlotInput::PointerMove { x, y, w, h } if hover_active => {
                    self.host.set_viewport_size(w, h);
                    let outcome = self.host.dispatch_pointer_move(state, x, y);
                    changed |= outcome.hover_changed || outcome.callback_fired;
                }
                SlotInput::PointerLeave => {
                    changed |= self.host.dispatch_pointer_leave(state);
                }
                SlotInput::Click { x, y, w, h } if click_active => {
                    self.host.set_viewport_size(w, h);
                    changed |= self.host.dispatch_click(state, x, y).callback_fired;
                }
                SlotInput::PointerMove { .. }
                | SlotInput::Click { .. }
                | SlotInput::Orbit { .. }
                | SlotInput::Pan { .. }
                | SlotInput::Zoom { .. } => {}
            }
        }
        self.host.set_viewport_size(lw, lh);
        changed
    }

    /// Synchronizes the orbit rig when `.orbit(...)` is added, updated, or removed.
    fn sync_orbit_rig(
        &mut self,
        el_orbit: Option<OrbitSpec>,
        aspect: f32,
        camera_override_updated: bool,
    ) {
        let effective_orbit = el_orbit.or_else(|| self.host.orbit_spec());
        match effective_orbit {
            Some(spec) if !self.host.has_explicit_camera() => match &mut self.orbit_rig {
                None => {
                    let rig = make_orbit_rig(spec);
                    self.host.set_camera_override(Some(rig.camera(aspect)));
                    self.orbit_rig = Some(rig);
                    self.authored_orbit = Some(spec);
                }
                Some(rig) => {
                    let orbit_changed = self.authored_orbit != Some(spec);
                    if orbit_changed {
                        rig.fov_y = spec.fov_y;
                        rig.fly_to(spec.target, spec.yaw, spec.pitch, spec.distance);
                        self.authored_orbit = Some(spec);
                    }
                    if orbit_changed || !camera_override_updated {
                        self.host.set_camera_override(Some(rig.camera(aspect)));
                    }
                }
            },
            _ => {
                self.orbit_rig = None;
                self.authored_orbit = None;
                self.host.set_camera_override(None);
            }
        }
    }

    /// Tracks 3D projection matrix / rect deltas when the 2D UI queries `scene_anchor`.
    fn update_projection_tracking(
        &mut self,
        camera: &Camera,
        rect_now: [f32; 4],
        slot_moving: bool,
        on_tick_moved: bool,
    ) -> bool {
        if !self.ui_queries_3d_projection {
            self.last_published_vp = None;
            self.last_published_rect = None;
            return false;
        }
        let vp_cols = camera.view_proj().to_cols_array();
        let projection_changed = self.last_published_vp.is_none_or(|prev| {
            prev.iter()
                .zip(vp_cols.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6)
        }) || self.last_published_rect.is_none_or(|prev| {
            prev.iter()
                .zip(rect_now.iter())
                .any(|(a, b)| (a - b).abs() > 0.25)
        });
        self.last_published_vp = Some(vp_cols);
        self.last_published_rect = Some(rect_now);
        projection_changed || slot_moving || on_tick_moved
    }
}

#[inline]
pub(super) fn rig_is_moving(rig: &SpringCamera) -> bool {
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
pub(super) fn decode_effect_data_orbit(data: [f32; 4]) -> Option<OrbitSpec> {
    if data[3].is_finite() && data[3] > 0.0 {
        Some(OrbitSpec::new(
            Vec3::new(data[0], data[1], data[2]),
            data[3],
        ))
    } else {
        None
    }
}

pub(super) struct ReconcileOutcome {
    pub(super) needs_ui_sync: bool,
    pub(super) any_animating: bool,
    pub(super) any_ui_tracks_3d: bool,
}

pub(super) struct GpuEncodeCtx<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) queue: &'a wgpu::Queue,
    pub(super) encoder: &'a mut wgpu::CommandEncoder,
    pub(super) surface_format: wgpu::TextureFormat,
    pub(super) layer_format: wgpu::TextureFormat,
}

fn encode_slot_on_gpu<S: 'static>(
    pool: &mut ViewportPool,
    gpu: &mut GpuEncodeCtx<'_>,
    info: &MountedSlotInfo,
    slot_state: &RetainedSlotState<S>,
    camera: &Camera,
    headless: bool,
) -> (Option<SlotPerfSnapshot>, bool) {
    match slot_state.postfx_override {
        Some(ov) => pool.set_slot_post_processing(info.mark, ov),
        None => pool.clear_slot_post_processing_override(info.mark),
    }
    if slot_state.gpu_timing_mode.is_enabled() || pool.has_slot(info.mark) {
        let vp = pool.viewport_mut(gpu.device, info.mark);
        let _ = apply_viewport_gpu_timing_mode(vp, gpu.queue, slot_state.gpu_timing_mode);
    }
    // A headless capture is one frame: converge temporal anti-aliasing first.
    if headless {
        pool.settle_slot_taa(
            info.mark,
            gpu.device,
            gpu.queue,
            slot_state.host.scene(),
            camera,
            info.pixel_size,
            gpu.surface_format,
        );
    }
    pool.encode_slot(
        info.mark,
        gpu.device,
        gpu.queue,
        gpu.encoder,
        slot_state.host.scene(),
        camera,
        info.pixel_size,
        gpu.surface_format,
    );
    if gpu.layer_format != gpu.surface_format {
        pool.prepare_slot_blit(info.mark, gpu.device, gpu.layer_format);
    }
    let taa_anim = taa_wants_frames(pool, info.mark, headless);
    let perf = pool
        .viewport(info.mark)
        .map(|vp| SlotPerfSnapshot::from_viewport(vp, gpu.device, slot_state.perf.last_stall));
    (perf, taa_anim)
}

impl<S: 'static> RelicCompositor<S> {
    pub(super) fn reconcile_mounted_slots(
        &mut self,
        state: &mut S,
        mounted: &[MountedSlotInfo],
        dt: f32,
        on_tick_ran: bool,
        mut gpu_ctx: Option<GpuEncodeCtx<'_>>,
    ) -> ReconcileOutcome {
        let mut outcome = ReconcileOutcome {
            needs_ui_sync: false,
            any_animating: false,
            any_ui_tracks_3d: false,
        };
        let headless = rune::is_headless();
        let mut mounted_retained_count = 0_usize;

        for info in mounted {
            if !is_retained_slot(info.mark) {
                continue;
            }
            mounted_retained_count += 1;
            self.reconcile_single_slot(
                state,
                info,
                dt,
                on_tick_ran,
                headless,
                gpu_ctx.as_mut(),
                &mut outcome,
            );
        }

        self.evict_idle_slots(mounted_retained_count);
        outcome
    }

    fn reconcile_single_slot(
        &mut self,
        state: &mut S,
        info: &MountedSlotInfo,
        dt: f32,
        on_tick_ran: bool,
        headless: bool,
        gpu_ctx: Option<&mut GpuEncodeCtx<'_>>,
        outcome: &mut ReconcileOutcome,
    ) {
        let pulled = pull_slot_frame_into::<S>(info.mark, &mut self.inputs_scratch);
        let view_dirty = pulled.view_dirty;
        let slot_state = self.slots.entry(info.mark).or_default();
        slot_state.last_seen_epoch = self.epoch;
        slot_state.apply_pulled_frame(pulled);

        let [ox, oy, lw, lh] = info.logical_rect;
        let aspect = lw.max(1.0) / lh.max(1.0);
        slot_state.host.set_viewport_size(lw, lh);
        slot_state.host.advance_time(dt);

        let el_orbit = slot_state
            .spec_orbit
            .or_else(|| decode_effect_data_orbit(info.data));

        // 1. First-mount bootstrap.
        let synced_this_frame = slot_state.bootstrap_if_needed(state, el_orbit, aspect);
        outcome.needs_ui_sync |= synced_this_frame;

        // 2. Orbit/pan/zoom gestures & SpringCamera step.
        let (has_pointer_events, camera_override_updated) =
            slot_state.apply_orbit_inputs(&self.inputs_scratch, dt, lh, aspect);

        // 3. Observer-gated pointer events (zero raycasts on PointerMove without hover observer).
        let state_or_hover_changed = has_pointer_events
            && slot_state.dispatch_pointer_events(state, &self.inputs_scratch, lw, lh);
        outcome.needs_ui_sync |= state_or_hover_changed;

        // 4. Run `.sync` only when state/view/time changed (skipped on pure `.orbit` frames).
        let should_sync = (!synced_this_frame
            && (view_dirty
                || state_or_hover_changed
                || on_tick_ran
                || slot_state.host.uses_continuous_time()))
            || (synced_this_frame && state_or_hover_changed);
        if should_sync && let Some(sync_fn) = slot_state.sync_fn.as_ref() {
            slot_state.host.sync_with(state, |s, cx| sync_fn(s, cx));
        }

        // 5. Synchronize orbit rig if `.orbit(...)` was added, updated, or removed.
        slot_state.sync_orbit_rig(el_orbit, aspect, camera_override_updated);

        let slot_moving = slot_state.host.uses_continuous_time()
            || slot_state.orbit_rig.as_ref().is_some_and(rig_is_moving);
        outcome.any_animating |= slot_moving;
        outcome.any_ui_tracks_3d |= slot_moving && slot_state.ui_queries_3d_projection;

        // 6. Encode 3D frame on GPU.
        let camera = slot_state.host.camera();
        let recorded_perf = if let Some(gpu) = gpu_ctx {
            let (perf, taa_anim) =
                encode_slot_on_gpu(&mut self.pool, gpu, info, slot_state, &camera, headless);
            outcome.any_animating |= taa_anim;
            if let Some(pf) = perf {
                slot_state.perf = pf;
            }
            perf
        } else {
            None
        };

        // 7. Zero-copy publish of lent `Scene` + 3D projection tracking.
        let on_tick_moved = should_sync
            && on_tick_ran
            && self
                .config
                .is_animating
                .as_ref()
                .is_none_or(|pred| pred(state));
        outcome.needs_ui_sync |= slot_state.update_projection_tracking(
            &camera,
            [ox, oy, lw, lh],
            slot_moving,
            on_tick_moved,
        );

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
            recorded_perf,
        );
    }

    /// Evicts long-unmounted retained slot hosts and prunes them from the mailbox.
    /// Skips the scan in the steady-state case where every tracked slot is mounted this frame.
    fn evict_idle_slots(&mut self, mounted_retained_count: usize) {
        if self.slots.len() <= mounted_retained_count {
            return;
        }
        let current_epoch = self.epoch;
        let mut evicted_marks = Vec::new();
        self.slots.retain(|&mark, s| {
            let keep = current_epoch.saturating_sub(s.last_seen_epoch) <= IDLE_SLOT_EVICT_FRAMES;
            if !keep {
                evicted_marks.push(mark);
            }
            keep
        });
        if !evicted_marks.is_empty() {
            prune_evicted_slots(evicted_marks);
        }
    }
}
