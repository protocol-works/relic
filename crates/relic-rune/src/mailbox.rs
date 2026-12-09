//! Thread-local declarative 3D slot registry, input mailbox, and zero-copy anchor/hover cache
//! connecting [`crate::RelicElExt`] view builders with [`crate::RelicCompositor`].

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;

use relic::prelude::{
    AnchorProjection, Camera, Cx3d, Key3d, NodeId, OrbitSpec, RenderStats, Scene, SceneView, Vec2,
    Vec3,
};
use relic::render::PostProcessConfig;

/// Base mark offset (`"RL"` prefix) reserved for automatic declarative `.with_scene3d` slots so
/// generated marks never collide with low manual `rune::effect(1..)` marks in hybrid apps.
const AUTO_SLOT_BASE: u32 = 0x524C_0001;

pub(crate) type SceneBuildFn<S> = Box<dyn Fn(&S, &mut Cx3d<'_>) -> SceneView<S>>;

#[derive(Clone, Copy, Debug)]
pub(crate) enum SlotInput {
    PointerMove { x: f32, y: f32, w: f32, h: f32 },
    PointerLeave,
    Click { x: f32, y: f32, w: f32, h: f32 },
    Orbit { dx: f32, dy: f32 },
    Pan { dx: f32, dy: f32, viewport_h: f32 },
    Zoom { factor: f32 },
}

pub(crate) struct TypedBuilderBox<S: 'static> {
    pub(crate) build: SceneBuildFn<S>,
}

pub(crate) struct AnchorSnapshot {
    pub(crate) scene: Scene,
    pub(crate) camera: Camera,
    pub(crate) viewport_origin: Vec2,
    pub(crate) viewport_size: Vec2,
    pub(crate) key_to_node: HashMap<Key3d, NodeId>,
}

#[derive(Default)]
struct SlotMailboxEntry {
    key: Option<Key3d>,
    erased_builder: Option<Box<dyn Any>>,
    canvas_orbit: Option<OrbitSpec>,
    postfx_override: Option<Option<PostProcessConfig>>,
    inputs: Vec<SlotInput>,
    hovered_chain: Vec<Key3d>,
    stats: RenderStats,
    anchor: Option<AnchorSnapshot>,
}

struct SlotMailbox {
    next_slot: u32,
    key_to_slot: HashMap<Key3d, u32>,
    entries: HashMap<u32, SlotMailboxEntry>,
    last_registered_slot: Option<u32>,
}

impl Default for SlotMailbox {
    fn default() -> Self {
        Self {
            next_slot: AUTO_SLOT_BASE,
            key_to_slot: HashMap::new(),
            entries: HashMap::new(),
            last_registered_slot: None,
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

/// Returns `true` when `slot` lies inside the automatic declarative `.with_scene3d` mark range.
#[inline]
pub(crate) const fn is_declarative_slot(slot: u32) -> bool {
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

/// Registers the latest declarative `SceneView<S>` builder closure for `slot` during a Rune 2D
/// `view()` pass.
pub(crate) fn register_slot_builder<S: 'static>(
    slot: u32,
    key: Key3d,
    build: SceneBuildFn<S>,
) -> bool {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        mb.last_registered_slot = Some(slot);
        let entry = mb.entries.entry(slot).or_default();
        entry.key = Some(key);
        entry.canvas_orbit = None;
        entry.postfx_override = None;
        entry.erased_builder = Some(Box::new(TypedBuilderBox { build }));
        !entry.hovered_chain.is_empty()
    })
}

/// Configures an explicit [`OrbitSpec`] on `slot` from [`crate::Canvas3d`].
pub(crate) fn set_slot_canvas_orbit(slot: u32, spec: OrbitSpec) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        mb.entries.entry(slot).or_default().canvas_orbit = Some(spec);
    });
}

/// Configures an explicit per-slot [`PostProcessConfig`] override (`Some(None)` disables HDR
/// post-processing on `slot`).
pub(crate) fn set_slot_postfx_override(slot: u32, postfx: Option<PostProcessConfig>) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        mb.entries.entry(slot).or_default().postfx_override = Some(postfx);
    });
}

/// Sets a post-processing override on the most recently registered `.with_scene3d` slot on the
/// current thread (supporting `el().with_scene3d(...).post_processing(...)`).
pub(crate) fn set_last_registered_slot_postfx(postfx: Option<PostProcessConfig>) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        if let Some(slot) = mb.last_registered_slot {
            mb.entries.entry(slot).or_default().postfx_override = Some(postfx);
        }
    });
}

/// Pushes an input event into `slot`'s frame queue.
pub(crate) fn push_slot_input(slot: u32, input: SlotInput) {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let entry = mb.entries.entry(slot).or_default();
        // Coalesce consecutive PointerLeave events to keep idle queues bounded.
        if matches!(input, SlotInput::PointerLeave)
            && matches!(entry.inputs.last(), Some(SlotInput::PointerLeave))
        {
            return;
        }
        entry.inputs.push(input);
    });
}

/// Queues [`SlotInput::PointerLeave`] on every slot that currently holds a hovered 3D node (invoked
/// when the pointer moves onto an [`crate::occlude_orbit`] 2D HUD panel).
pub(crate) fn broadcast_occluder_hover_clear() {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        for entry in mb.entries.values_mut() {
            if !entry.hovered_chain.is_empty()
                && !matches!(entry.inputs.last(), Some(SlotInput::PointerLeave))
            {
                entry.inputs.push(SlotInput::PointerLeave);
            }
        }
    });
}

pub(crate) struct PulledSlotFrame<S: 'static> {
    pub(crate) builder: Option<SceneBuildFn<S>>,
    pub(crate) canvas_orbit: Option<OrbitSpec>,
    pub(crate) postfx_override: Option<Option<PostProcessConfig>>,
    pub(crate) inputs: Vec<SlotInput>,
    pub(crate) returned_scene: Option<Scene>,
}

/// Drains pending builder, configuration overrides, queued inputs, and any previously lent
/// [`Scene`] for `slot`.
pub(crate) fn pull_slot_frame<S: 'static>(slot: u32) -> PulledSlotFrame<S> {
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let Some(entry) = mb.entries.get_mut(&slot) else {
            return PulledSlotFrame {
                builder: None,
                canvas_orbit: None,
                postfx_override: None,
                inputs: Vec::new(),
                returned_scene: None,
            };
        };
        let builder = entry
            .erased_builder
            .take()
            .and_then(|b| b.downcast::<TypedBuilderBox<S>>().ok())
            .map(|boxed| boxed.build);
        let returned_scene = entry.anchor.take().map(|snap| snap.scene);
        PulledSlotFrame {
            builder,
            canvas_orbit: entry.canvas_orbit,
            postfx_override: entry.postfx_override,
            inputs: std::mem::take(&mut entry.inputs),
            returned_scene,
        }
    })
}

/// Publishes the latest reconciled [`Scene`] (via zero-copy swap), active [`Camera`], key map,
/// hovered key chain, and [`RenderStats`] for `slot` so 2D UI queries (`scene_anchor`,
/// `scene_is_hovered`, `scene_stats`) observe exact current-frame 3D state.
pub(crate) fn publish_slot_snapshot(
    slot: u32,
    reconciler_scene: &mut Scene,
    camera: Camera,
    viewport_origin: Vec2,
    viewport_size: Vec2,
    key_to_node: HashMap<Key3d, NodeId>,
    hovered_chain: Vec<Key3d>,
    stats: Option<RenderStats>,
) {
    let mut lent_scene = Scene::new();
    std::mem::swap(&mut lent_scene, reconciler_scene);
    MAILBOX.with(|m| {
        let mut mb = m.borrow_mut();
        let entry = mb.entries.entry(slot).or_default();
        entry.hovered_chain = hovered_chain;
        if let Some(st) = stats {
            entry.stats = st;
        }
        entry.anchor = Some(AnchorSnapshot {
            scene: lent_scene,
            camera,
            viewport_origin,
            viewport_size,
            key_to_node,
        });
    });
}

/// Clears runtime snapshot, hover, and input state for `slots` when a [`crate::RelicCompositor`]
/// drops so sequential headless tests sharing a thread start from a clean slate.
pub(crate) fn clear_slots_runtime_state(slots: impl IntoIterator<Item = u32>) {
    let _ = MAILBOX.try_with(|m| {
        let mut mb = m.borrow_mut();
        for slot in slots {
            if let Some(entry) = mb.entries.get_mut(&slot) {
                entry.inputs.clear();
                entry.hovered_chain.clear();
                entry.stats = RenderStats::default();
                entry.anchor = None;
            }
        }
    });
}

/// Projects `local_offset` in `node_key`'s local space into 2D logical `[x, y]` coordinates inside
/// the declarative 3D viewport identified by `viewport_key` (including depth-tested occlusion
/// against opaque 3D geometry).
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
    let slot = lookup_slot_key(&vp_key)?;
    MAILBOX.with(|m| {
        let mb = m.borrow();
        let snap = mb.entries.get(&slot)?.anchor.as_ref()?;
        let &node = snap.key_to_node.get(&n_key)?;
        snap.scene.project_node_anchor(
            &snap.camera,
            node,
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
    let slot = lookup_slot_key(&vp_key)?;
    MAILBOX.with(|m| {
        let mb = m.borrow();
        let snap = mb.entries.get(&slot)?.anchor.as_ref()?;
        let &node = snap.key_to_node.get(&n_key)?;
        let mut proj = snap.scene.project_node_anchor(
            &snap.camera,
            node,
            local_offset,
            snap.viewport_size.x,
            snap.viewport_size.y,
        )?;
        proj.screen[0] += snap.viewport_origin.x;
        proj.screen[1] += snap.viewport_origin.y;
        Some(proj)
    })
}

/// Returns `true` if `node_key` (or a pickable descendant inside its `group3d` subtree) is
/// currently hovered inside the declarative 3D viewport `viewport_key`.
pub fn scene_is_hovered(viewport_key: impl Into<Key3d>, node_key: impl Into<Key3d>) -> bool {
    let vp_key = viewport_key.into();
    let n_key = node_key.into();
    let Some(slot) = lookup_slot_key(&vp_key) else {
        return false;
    };
    MAILBOX.with(|m| {
        let mb = m.borrow();
        mb.entries
            .get(&slot)
            .is_some_and(|e| e.hovered_chain.contains(&n_key))
    })
}

/// Latest GPU [`RenderStats`] recorded for the declarative 3D viewport `viewport_key`.
pub fn scene_stats(viewport_key: impl Into<Key3d>) -> RenderStats {
    let vp_key = viewport_key.into();
    let Some(slot) = lookup_slot_key(&vp_key) else {
        return RenderStats::default();
    };
    MAILBOX.with(|m| {
        let mb = m.borrow();
        mb.entries
            .get(&slot)
            .map_or_else(RenderStats::default, |e| e.stats)
    })
}
