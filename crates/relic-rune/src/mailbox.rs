//! Thread-local retained 3D slot registry, input mailbox, and zero-copy anchor/hover cache
//! connecting [`crate::RelicElExt`] / [`crate::Canvas3d`] view builders with
//! [`crate::RelicCompositor`].

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;

use relic::prelude::{
    AnchorProjection, BackgroundClickHandler, Camera, Cx3d, HitHandler, HoverChangeHandler, Key3d,
    OrbitSpec, RenderStats, Scene, Vec2, Vec3,
};
use relic::render::PostProcessConfig;

use crate::perf::{GpuTimingMode, SlotPerfSnapshot};

/// Base mark offset (`"RL"` prefix) reserved for automatic retained `.with_scene3d` / `canvas3d`
/// slots so generated marks never collide with low manual `rune::effect(1..)` marks in hybrid apps.
const AUTO_SLOT_BASE: u32 = 0x524C_0001;

pub(crate) type SceneInitFn = Box<dyn Fn(&mut Cx3d<'_>)>;
pub(crate) type SceneSyncFn<S> = Box<dyn Fn(&S, &mut Cx3d<'_>)>;

/// Authored configuration for a retained 3D viewport slot registered during a Rune `view()` pass.
pub(crate) struct SceneSlotSpec<S: 'static> {
    pub(crate) orbit: Option<OrbitSpec>,
    pub(crate) postfx_override: Option<Option<PostProcessConfig>>,
    pub(crate) init: Option<SceneInitFn>,
    pub(crate) sync: Option<SceneSyncFn<S>>,
    pub(crate) on_click: Option<HitHandler<S>>,
    pub(crate) on_background_click: Option<BackgroundClickHandler<S>>,
    pub(crate) on_hover: Option<HitHandler<S>>,
    pub(crate) on_hover_change: Option<HoverChangeHandler<S>>,
}

impl<S: 'static> Default for SceneSlotSpec<S> {
    fn default() -> Self {
        Self {
            orbit: None,
            postfx_override: None,
            init: None,
            sync: None,
            on_click: None,
            on_background_click: None,
            on_hover: None,
            on_hover_change: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SlotInput {
    PointerMove { x: f32, y: f32, w: f32, h: f32 },
    PointerLeave,
    Click { x: f32, y: f32, w: f32, h: f32 },
    Orbit { dx: f32, dy: f32 },
    Pan { dx: f32, dy: f32, viewport_h: f32 },
    Zoom { factor: f32 },
}

/// Zero-copy lent [`Scene`] snapshot (carrying its native `Key3d ↔ NodeId` table with zero
/// `HashMap` cloning) used by [`scene_anchor`] and [`scene_window_anchor`].
pub(crate) struct AnchorSnapshot {
    pub(crate) scene: Scene,
    pub(crate) camera: Camera,
    pub(crate) viewport_origin: Vec2,
    pub(crate) viewport_size: Vec2,
}

#[derive(Default)]
struct SlotMailboxEntry {
    key: Option<Key3d>,
    erased_spec: Option<Box<dyn Any>>,
    view_dirty: bool,
    el_postfx_override: Option<Option<PostProcessConfig>>,
    ui_observes_hover: bool,
    host_observes_hover: bool,
    ui_queries_3d_projection: bool,
    inputs: Vec<SlotInput>,
    hovered_any: bool,
    hovered_chain: Vec<Key3d>,
    stats: RenderStats,
    perf: SlotPerfSnapshot,
    gpu_timing_mode: GpuTimingMode,
    anchor: Option<AnchorSnapshot>,
}

struct SlotMailbox {
    next_slot: u32,
    key_to_slot: HashMap<Key3d, u32>,
    entries: HashMap<u32, SlotMailboxEntry>,
    last_registered_slot: Option<u32>,
    hovered_slot_count: usize,
}

impl Default for SlotMailbox {
    fn default() -> Self {
        Self {
            next_slot: AUTO_SLOT_BASE,
            key_to_slot: HashMap::new(),
            entries: HashMap::new(),
            last_registered_slot: None,
            hovered_slot_count: 0,
        }
    }
}

impl SlotMailbox {
    fn intern_slot(&mut self, key: Key3d) -> u32 {
        if let Some(&existing) = self.key_to_slot.get(&key) {
            return existing;
        }
        let id = self.next_slot;
        self.next_slot = self.next_slot.saturating_add(1);
        self.key_to_slot.insert(key.clone(), id);
        let entry = self.entries.entry(id).or_default();
        entry.key = Some(key);
        id
    }
}

thread_local! {
    static MAILBOX: RefCell<SlotMailbox> = RefCell::new(SlotMailbox::default());
}

/// Returns `true` when `slot` lies inside the automatic retained `.with_scene3d` mark range.
#[inline]
pub(crate) const fn is_retained_slot(slot: u32) -> bool {
    slot >= AUTO_SLOT_BASE
}

/// Interns `key` into a deterministic per-thread non-zero `u32` Rune effect mark.
pub(crate) fn intern_slot_key(key: Key3d) -> u32 {
    MAILBOX.with(|m| m.borrow_mut().intern_slot(key))
}

/// Looks up an already-interned `slot_id` for `key`, if registered on this thread.
pub(crate) fn lookup_slot_key(key: &Key3d) -> Option<u32> {
    MAILBOX.with(|m| m.borrow().key_to_slot.get(key).copied())
}

/// Registers the latest retained [`SceneSlotSpec<S>`] for `slot` during a Rune 2D `view()` pass.
/// Returns `(hovered_any, hover_observer_active)` for cursor selection and pointer-move wiring.
pub(crate) fn register_slot_scene<S: 'static>(
    slot: u32,
    key: Key3d,
    spec: SceneSlotSpec<S>,
) -> (bool, bool) {
    let spec_has_hover = spec.on_hover.is_some() || spec.on_hover_change.is_some();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        mb.last_registered_slot = Some(slot);
        let entry = mb.entries.entry(slot).or_default();
        entry.key = Some(key);
        entry.el_postfx_override = None;
        entry.erased_spec = Some(Box::new(spec));
        entry.view_dirty = true;
        let hover_active = spec_has_hover || entry.host_observes_hover || entry.ui_observes_hover;
        (entry.hovered_any, hover_active)
    })
}

/// Sets a post-processing override on the most recently registered `.with_scene3d` slot on the
/// current thread (supporting `el().with_scene3d(...).post_processing(...)`).
pub(crate) fn set_last_registered_slot_postfx(postfx: Option<PostProcessConfig>) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        if let Some(slot) = mb.last_registered_slot {
            mb.entries.entry(slot).or_default().el_postfx_override = Some(postfx);
        }
    });
}

/// Pushes an input event into `slot`'s frame queue.
pub(crate) fn push_slot_input(slot: u32, input: SlotInput) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let entry = mb.entries.entry(slot).or_default();
        // Coalesce consecutive identical-kind motion/camera events to keep queues bounded O(1)
        // under high-polling-rate mice and trackpad momentum scrolling.
        match (entry.inputs.last_mut(), input) {
            (Some(SlotInput::PointerLeave), SlotInput::PointerLeave) => return,
            (Some(last @ SlotInput::PointerMove { .. }), SlotInput::PointerMove { .. }) => {
                *last = input;
                return;
            }
            (
                Some(SlotInput::Orbit { dx, dy }),
                SlotInput::Orbit {
                    dx: add_dx,
                    dy: add_dy,
                },
            ) => {
                *dx += add_dx;
                *dy += add_dy;
                return;
            }
            (
                Some(SlotInput::Pan { dx, dy, viewport_h }),
                SlotInput::Pan {
                    dx: add_dx,
                    dy: add_dy,
                    viewport_h: next_h,
                },
            ) => {
                *dx += add_dx;
                *dy += add_dy;
                *viewport_h = (*viewport_h).max(next_h);
                return;
            }
            (Some(SlotInput::Zoom { factor }), SlotInput::Zoom { factor: next })
                if next.is_finite() && next > 0.0 =>
            {
                let combined = *factor * next;
                if combined.is_finite() && combined > 0.0 {
                    *factor = combined;
                }
                return;
            }
            _ => {}
        }
        entry.inputs.push(input);
    });
}

/// Queues [`SlotInput::PointerLeave`] on every slot that currently holds a hovered 3D node (invoked
/// when the pointer moves onto an [`crate::occlude_orbit`] 2D HUD panel).
///
/// Runs in `O(1)` when no 3D slot is currently hovered.
pub(crate) fn broadcast_occluder_hover_clear() {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        if mb.hovered_slot_count == 0 {
            return;
        }
        for entry in mb.entries.values_mut() {
            if entry.hovered_any && !matches!(entry.inputs.last(), Some(SlotInput::PointerLeave)) {
                entry.inputs.push(SlotInput::PointerLeave);
            }
        }
    });
}

pub(crate) struct PulledSlotFrame<S: 'static> {
    pub(crate) spec: Option<SceneSlotSpec<S>>,
    pub(crate) view_dirty: bool,
    pub(crate) el_postfx_override: Option<Option<PostProcessConfig>>,
    pub(crate) ui_observes_hover: bool,
    pub(crate) ui_queries_3d_projection: bool,
    pub(crate) gpu_timing_mode: GpuTimingMode,
    pub(crate) returned_scene: Option<Scene>,
}

/// Drains pending slot registration, queued inputs (reusing both mailbox and caller `Vec`
/// capacities with zero per-frame heap allocation), UI observation flags, and any previously lent
/// [`Scene`] for `slot`.
pub(crate) fn pull_slot_frame_into<S: 'static>(
    slot: u32,
    inputs_out: &mut Vec<SlotInput>,
) -> PulledSlotFrame<S> {
    inputs_out.clear();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let Some(entry) = mb.entries.get_mut(&slot) else {
            return PulledSlotFrame {
                spec: None,
                view_dirty: false,
                el_postfx_override: None,
                ui_observes_hover: false,
                ui_queries_3d_projection: false,
                gpu_timing_mode: GpuTimingMode::Off,
                returned_scene: None,
            };
        };
        let spec = entry
            .erased_spec
            .take()
            .and_then(|b| b.downcast::<SceneSlotSpec<S>>().ok())
            .map(|boxed| *boxed);
        let view_dirty = std::mem::take(&mut entry.view_dirty);
        let ui_observes_hover = entry.ui_observes_hover;
        let ui_queries_3d_projection = entry.ui_queries_3d_projection;
        let gpu_timing_mode = entry.gpu_timing_mode;
        if view_dirty {
            entry.ui_observes_hover = false;
            entry.ui_queries_3d_projection = false;
        }
        let returned_scene = entry.anchor.take().map(|snap| snap.scene);
        inputs_out.append(&mut entry.inputs);
        PulledSlotFrame {
            spec,
            view_dirty,
            el_postfx_override: entry.el_postfx_override,
            ui_observes_hover,
            ui_queries_3d_projection,
            gpu_timing_mode,
            returned_scene,
        }
    })
}

#[cfg(test)]
pub(crate) fn pull_slot_frame<S: 'static>(slot: u32) -> (PulledSlotFrame<S>, Vec<SlotInput>) {
    let mut inputs = Vec::new();
    let frame = pull_slot_frame_into(slot, &mut inputs);
    (frame, inputs)
}

/// Drains only the updated [`SceneSlotSpec<S>`] and UI query flags produced by the compositor's own
/// same-frame `needs_ui_sync` `rt.frame(0.0)` layout pass, leaving the lent [`Scene`] intact and
/// resetting `view_dirty` so subsequent pure orbit frames skip `.sync`.
pub(crate) fn pull_ui_sync_registration<S: 'static>(
    slot: u32,
) -> (
    Option<SceneSlotSpec<S>>,
    Option<Option<PostProcessConfig>>,
    bool,
    bool,
) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let Some(entry) = mb.entries.get_mut(&slot) else {
            return (None, None, false, false);
        };
        let spec = entry
            .erased_spec
            .take()
            .and_then(|b| b.downcast::<SceneSlotSpec<S>>().ok())
            .map(|boxed| *boxed);
        entry.view_dirty = false;
        let obs_hover = std::mem::take(&mut entry.ui_observes_hover);
        let queries_proj = std::mem::take(&mut entry.ui_queries_3d_projection);
        (spec, entry.el_postfx_override, obs_hover, queries_proj)
    })
}

/// Publishes the latest retained [`Scene`] (via zero-copy `std::mem::swap`, carrying its native
/// `Key3d ↔ NodeId` index with zero `HashMap` cloning), active [`Camera`], hovered key chain, and
/// [`RenderStats`] for `slot` so 2D UI queries (`scene_anchor`, `scene_is_hovered`, `scene_stats`)
/// observe exact current-frame 3D state.
#[expect(
    clippy::too_many_arguments,
    reason = "slot snapshot packs lent scene, camera, viewport rect, hover state, and optional stats"
)]
pub(crate) fn publish_slot_snapshot(
    slot: u32,
    host_scene: &mut Scene,
    camera: Camera,
    viewport_origin: Vec2,
    viewport_size: Vec2,
    hovered_any: bool,
    host_observes_hover: bool,
    hovered_chain: &[Key3d],
    perf: Option<SlotPerfSnapshot>,
) {
    let mut lent_scene = Scene::new();
    std::mem::swap(&mut lent_scene, host_scene);
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let entry = mb.entries.entry(slot).or_default();
        let prev_hovered = entry.hovered_any;
        entry.hovered_any = hovered_any;
        entry.host_observes_hover = host_observes_hover;
        if entry.hovered_chain.as_slice() != hovered_chain {
            entry.hovered_chain.clear();
            entry.hovered_chain.extend_from_slice(hovered_chain);
        }
        if let Some(pf) = perf {
            entry.stats = pf.stats;
            entry.perf = pf;
        }
        entry.anchor = Some(AnchorSnapshot {
            scene: lent_scene,
            camera,
            viewport_origin,
            viewport_size,
        });
        match (prev_hovered, hovered_any) {
            (false, true) => mb.hovered_slot_count = mb.hovered_slot_count.saturating_add(1),
            (true, false) => mb.hovered_slot_count = mb.hovered_slot_count.saturating_sub(1),
            _ => {}
        }
    });
}

/// Clears runtime snapshot, hover, and input state for `slots` when a [`crate::RelicCompositor`]
/// drops so sequential headless tests sharing a thread start from a clean slate.
pub(crate) fn clear_slots_runtime_state(slots: impl IntoIterator<Item = u32>) {
    let _ = MAILBOX.try_with(|m| {
        let mut mb = m.borrow_mut();
        for slot in slots {
            if let Some(entry) = mb.entries.get_mut(&slot) {
                let was_hovered = entry.hovered_any;
                entry.inputs.clear();
                entry.hovered_any = false;
                entry.host_observes_hover = false;
                entry.hovered_chain.clear();
                entry.view_dirty = false;
                entry.ui_observes_hover = false;
                entry.ui_queries_3d_projection = false;
                entry.stats = RenderStats::default();
                entry.perf = SlotPerfSnapshot::default();
                entry.gpu_timing_mode = GpuTimingMode::Off;
                entry.anchor = None;
                if was_hovered {
                    mb.hovered_slot_count = mb.hovered_slot_count.saturating_sub(1);
                }
            }
        }
    });
}

/// Prunes evicted long-unmounted slots completely from the thread-local mailbox (both `entries`
/// and `key_to_slot`) so dynamic viewports never leak memory.
pub(crate) fn prune_evicted_slots(slots: impl IntoIterator<Item = u32>) {
    let _ = MAILBOX.try_with(|m| {
        let mut mb = m.borrow_mut();
        for slot in slots {
            if let Some(removed) = mb.entries.remove(&slot) {
                if removed.hovered_any {
                    mb.hovered_slot_count = mb.hovered_slot_count.saturating_sub(1);
                }
                if let Some(key) = removed.key
                    && mb.key_to_slot.get(&key) == Some(&slot)
                {
                    mb.key_to_slot.remove(&key);
                }
            }
            if mb.last_registered_slot == Some(slot) {
                mb.last_registered_slot = None;
            }
        }
    });
}

/// Projects `local_offset` in `node_key`'s local space into 2D logical `[x, y]` coordinates inside
/// the retained 3D viewport identified by `viewport_key` (including depth-tested occlusion against
/// opaque 3D geometry).
///
/// For full-bleed viewports at `(0, 0)`, viewport-local coordinates match window coordinates; use
/// [`scene_window_anchor`] when pinning a root-level overlay above a split-pane viewport offset
/// from the window's top-left corner.
pub fn scene_anchor(
    viewport_key: impl Into<Key3d>,
    node_key: impl Into<Key3d>,
    local_offset: Vec3,
) -> Option<AnchorProjection> {
    let vp_key = viewport_key.into();
    let n_key = node_key.into();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let slot = *mb.key_to_slot.get(&vp_key)?;
        let entry = mb.entries.get_mut(&slot)?;
        entry.ui_queries_3d_projection = true;
        let snap = entry.anchor.as_ref()?;
        snap.scene.project_key_anchor(
            &snap.camera,
            n_key,
            local_offset,
            snap.viewport_size.x,
            snap.viewport_size.y,
        )
    })
}

/// Like [`scene_anchor`], adding the 3D viewport's laid-out `(x, y)` window origin so the returned
/// `screen` coordinates lie in window layout points even when the 3D viewport sits inside a nested
/// split pane or card.
pub fn scene_window_anchor(
    viewport_key: impl Into<Key3d>,
    node_key: impl Into<Key3d>,
    local_offset: Vec3,
) -> Option<AnchorProjection> {
    let vp_key = viewport_key.into();
    let n_key = node_key.into();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let slot = *mb.key_to_slot.get(&vp_key)?;
        let entry = mb.entries.get_mut(&slot)?;
        entry.ui_queries_3d_projection = true;
        let snap = entry.anchor.as_ref()?;
        let mut proj = snap.scene.project_key_anchor(
            &snap.camera,
            n_key,
            local_offset,
            snap.viewport_size.x,
            snap.viewport_size.y,
        )?;
        proj.screen[0] += snap.viewport_origin.x;
        proj.screen[1] += snap.viewport_origin.y;
        Some(proj)
    })
}

/// Returns `true` if `node_key` (or a pickable descendant inside its group subtree) is currently
/// hovered inside the retained 3D viewport `viewport_key`.
///
/// Calling this function marks the slot as observing hover state so `RelicCompositor` enables
/// pointer hover picking automatically.
pub fn scene_is_hovered(viewport_key: impl Into<Key3d>, node_key: impl Into<Key3d>) -> bool {
    let vp_key = viewport_key.into();
    let n_key = node_key.into();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let Some(&slot) = mb.key_to_slot.get(&vp_key) else {
            return false;
        };
        let Some(entry) = mb.entries.get_mut(&slot) else {
            return false;
        };
        entry.ui_observes_hover = true;
        entry.hovered_chain.contains(&n_key)
    })
}

/// Latest GPU [`RenderStats`] recorded for the retained 3D viewport `viewport_key`.
pub fn scene_stats(viewport_key: impl Into<Key3d>) -> RenderStats {
    let vp_key = viewport_key.into();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let Some(&slot) = mb.key_to_slot.get(&vp_key) else {
            return RenderStats::default();
        };
        let Some(entry) = mb.entries.get_mut(&slot) else {
            return RenderStats::default();
        };
        entry.ui_queries_3d_projection = true;
        entry.stats
    })
}

/// Latest zero-allocation [`SlotPerfSnapshot`] (`RenderStats`, `CpuFrameTimings`, top `GpuTimings`
/// passes, and sticky `FrameTrace` stall summary) recorded for the retained 3D viewport
/// `viewport_key`.
pub fn scene_perf(viewport_key: impl Into<Key3d>) -> SlotPerfSnapshot {
    let vp_key = viewport_key.into();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let Some(&slot) = mb.key_to_slot.get(&vp_key) else {
            return SlotPerfSnapshot::default();
        };
        let Some(entry) = mb.entries.get_mut(&slot) else {
            return SlotPerfSnapshot::default();
        };
        entry.ui_queries_3d_projection = true;
        entry.perf
    })
}

/// Configures per-pass GPU timestamp-query mode (`Off`, `Coarse`, or `Detailed`) for the retained
/// 3D viewport `viewport_key` without waking or keeping an idle compositor animating.
pub fn set_scene_gpu_timing_mode(viewport_key: impl Into<Key3d>, mode: GpuTimingMode) {
    let vp_key = viewport_key.into();
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let slot = mb.intern_slot(vp_key);
        if let Some(entry) = mb.entries.get_mut(&slot) {
            entry.gpu_timing_mode = mode;
        }
    });
}
