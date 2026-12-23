//! Modifier trait ([`RelicElExt`]), retained 3D slot configurator ([`Scene3d`]), standalone
//! [`Canvas3d`] builder ([`canvas3d`]), low-level [`ViewportSlot`] controls ([`viewport_slot`]),
//! and 2D-over-3D HUD helpers ([`occlude_orbit`], [`anchor_pin`], [`rune_srgb_color`]).

use std::fmt;
use std::rc::Rc;
use std::sync::LazyLock;

use relic::prelude::{
    AnchorProjection, Cx3d, HitEvent, Key3d, OrbitSpec, PostProcessConfig, Ray, Vec3,
};
use rune::theme::srgb_decode;
use rune::{Color, Cursor, Drag, El, MagnifyHandler, Phase, PointerButton, Tx, WheelHandler, el};

use crate::mailbox::{
    SceneSlotSpec, SlotInput, broadcast_occluder_hover_clear, intern_slot_key, push_slot_input,
    register_slot_scene, set_last_registered_slot_postfx,
};

/// Maximum pointer travel in logical points between `Phase::Down` and `Phase::Up` treated as a 3D
/// click rather than a camera orbit/pan gesture.
pub const DEFAULT_CLICK_DRAG_THRESHOLD_PX: f32 = 5.0;

/// Radians of camera yaw/pitch rotation per logical point of pointer drag.
pub const DEFAULT_ORBIT_SENSITIVITY: f32 = 0.0072;

/// Exponential scroll-wheel zoom sensitivity (`factor = (-dy * sensitivity).exp()`).
pub const DEFAULT_ZOOM_WHEEL_SENSITIVITY: f32 = 0.0018;

/// Explicit single-gesture interaction state machine for 3D viewports.
///
/// Stored per active [`rune::Drag`] gesture so multi-window viewports remain isolated across `view`
/// rebuilds without boolean or `Option` mode clusters.
#[derive(Clone, Copy, Debug, PartialEq)]
enum GestureState {
    Idle,
    /// Primary press whose cumulative travel has not yet reached `click_threshold`; still orbits
    /// incrementally so camera response has zero deadzone, and promotes to [`Self::Orbit`] as soon
    /// as travel reaches `click_threshold`.
    PrimaryPress {
        last_offset: [f32; 2],
    },
    /// Active primary-button camera orbit drag; releasing the button will not fire a 3D click even
    /// if the pointer returns near its press origin.
    Orbit {
        last_offset: [f32; 2],
    },
    /// Active secondary/middle/modifier camera pan drag; never fires a 3D click on release.
    Pan {
        last_offset: [f32; 2],
    },
    /// Active 3D gizmo handle drag (`TransformControls`); suppresses camera orbit/pan and click.
    Gizmo,
}

impl GestureState {
    const TAG_IDLE: u32 = 0;
    const TAG_PRIMARY_PRESS: u32 = 1;
    const TAG_ORBIT: u32 = 2;
    const TAG_PAN: u32 = 3;
    const TAG_GIZMO: u32 = 4;

    fn load(d: &Drag) -> Self {
        let last_offset = d.data_xy();
        match d.data.to_bits() {
            Self::TAG_PRIMARY_PRESS => Self::PrimaryPress { last_offset },
            Self::TAG_ORBIT => Self::Orbit { last_offset },
            Self::TAG_PAN => Self::Pan { last_offset },
            Self::TAG_GIZMO => Self::Gizmo,
            _ => Self::Idle,
        }
    }

    fn store(self, d: &mut Drag) {
        let (tag, xy) = match self {
            Self::Idle => (Self::TAG_IDLE, [0.0, 0.0]),
            Self::PrimaryPress { last_offset } => (Self::TAG_PRIMARY_PRESS, last_offset),
            Self::Orbit { last_offset } => (Self::TAG_ORBIT, last_offset),
            Self::Pan { last_offset } => (Self::TAG_PAN, last_offset),
            Self::Gizmo => (Self::TAG_GIZMO, [0.0, 0.0]),
        };
        d.data = f32::from_bits(tag);
        d.set_data_xy(xy);
    }
}

#[derive(Clone, Copy, Debug)]
enum GestureEvent {
    Down {
        pan: bool,
        gizmo_claimed: bool,
    },
    Move {
        dx: f32,
        dy: f32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        pan: bool,
    },
    Up {
        dx: f32,
        dy: f32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        cancelled: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GestureEffect {
    Orbit { dx: f32, dy: f32 },
    Pan { dx: f32, dy: f32, w: f32, h: f32 },
    GizmoMove { x: f32, y: f32, w: f32, h: f32 },
    GizmoEnd,
    Click { x: f32, y: f32, w: f32, h: f32 },
}

/// The zoom factor for a pinch that changed magnification by `delta` (`1.0 + delta` scales the
/// view): spreading the fingers (`delta > 0`) gives a factor below one, which moves the camera
/// in, as scrolling the wheel forward does. A delta that would collapse or flip the view, or is
/// not finite, zooms by nothing.
fn pinch_zoom_factor(delta: f32) -> f32 {
    let scale = 1.0 + delta;
    if scale.is_finite() && scale > 0.05 {
        scale.recip()
    } else {
        1.0
    }
}

fn step_gesture(
    state: &mut GestureState,
    event: GestureEvent,
    click_threshold: f32,
) -> Option<GestureEffect> {
    match event {
        GestureEvent::Down { pan, gizmo_claimed } => {
            *state = if gizmo_claimed {
                GestureState::Gizmo
            } else if pan {
                GestureState::Pan {
                    last_offset: [0.0, 0.0],
                }
            } else {
                GestureState::PrimaryPress {
                    last_offset: [0.0, 0.0],
                }
            };
            None
        }
        GestureEvent::Move {
            dx,
            dy,
            x,
            y,
            w,
            h,
            pan,
        } => match *state {
            GestureState::Gizmo => {
                (w > 1.0 && h > 1.0).then_some(GestureEffect::GizmoMove { x, y, w, h })
            }
            GestureState::Idle => None,
            GestureState::PrimaryPress { last_offset }
            | GestureState::Orbit { last_offset }
            | GestureState::Pan { last_offset } => {
                let frame_dx = dx - last_offset[0];
                let frame_dy = dy - last_offset[1];
                let next_offset = [dx, dy];
                let exceeded_click = dx.hypot(dy) >= click_threshold;
                *state = match (*state, pan) {
                    (_, true) => GestureState::Pan {
                        last_offset: next_offset,
                    },
                    (GestureState::Pan { .. }, false) | (GestureState::Orbit { .. }, false) => {
                        GestureState::Orbit {
                            last_offset: next_offset,
                        }
                    }
                    (GestureState::PrimaryPress { .. }, false) if exceeded_click => {
                        GestureState::Orbit {
                            last_offset: next_offset,
                        }
                    }
                    _ => GestureState::PrimaryPress {
                        last_offset: next_offset,
                    },
                };
                if frame_dx == 0.0 && frame_dy == 0.0 {
                    None
                } else if pan {
                    Some(GestureEffect::Pan {
                        dx: frame_dx,
                        dy: frame_dy,
                        w,
                        h,
                    })
                } else {
                    Some(GestureEffect::Orbit {
                        dx: frame_dx,
                        dy: frame_dy,
                    })
                }
            }
        },
        GestureEvent::Up {
            dx,
            dy,
            x,
            y,
            w,
            h,
            cancelled,
        } => {
            let prior = *state;
            *state = GestureState::Idle;
            match prior {
                GestureState::Gizmo => Some(GestureEffect::GizmoEnd),
                GestureState::PrimaryPress { .. }
                    if !cancelled && dx.hypot(dy) < click_threshold && w > 1.0 && h > 1.0 =>
                {
                    Some(GestureEffect::Click { x, y, w, h })
                }
                GestureState::Idle
                | GestureState::PrimaryPress { .. }
                | GestureState::Orbit { .. }
                | GestureState::Pan { .. } => None,
            }
        }
    }
}

/// Fluent retained 3D scene slot builder passed to [`RelicElExt::with_scene3d`].
///
/// Configure one-time setup via [`.init(|cx| ...)`](Self::init), `O(k)` state synchronization via
/// [`.sync(|state, cx| ...)`](Self::sync), damped camera controls via
/// [`.orbit(target, distance)`](Self::orbit), HDR post-processing via
/// [`.post_processing(...)`](Self::post_processing), and key-delegated interaction handlers via
/// [`.on_click(...)`](Self::on_click), [`.on_background_click(...)`](Self::on_background_click),
/// [`.on_hover(...)`](Self::on_hover), and [`.on_hover_change(...)`](Self::on_hover_change).
pub struct Scene3d<S: 'static = ()> {
    pub(crate) spec: SceneSlotSpec<S>,
}

impl<S: 'static> fmt::Debug for Scene3d<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scene3d")
            .field("orbit", &self.spec.orbit)
            .field("has_init", &self.spec.init.is_some())
            .field("has_sync", &self.spec.sync.is_some())
            .finish_non_exhaustive()
    }
}

impl<S: 'static> Default for Scene3d<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: 'static> Scene3d<S> {
    /// Creates an empty retained 3D scene configurator.
    pub fn new() -> Self {
        Self {
            spec: SceneSlotSpec::default(),
        }
    }

    /// Configures a damped interactive [`relic::prelude::SpringCamera`] orbit around `target` at
    /// `distance` world units (preserving any previously configured angles or FOV).
    #[must_use]
    pub fn orbit(mut self, target: Vec3, distance: f32) -> Self {
        let mut spec = OrbitSpec::new(target, distance);
        if let Some(prev) = self.spec.orbit {
            spec = spec
                .with_angles(prev.yaw, prev.pitch)
                .with_fov_y(prev.fov_y);
        }
        self.spec.orbit = Some(spec);
        self
    }

    /// Customizes the initial `(yaw, pitch)` orbit angles in radians.
    #[must_use]
    pub fn orbit_angles(mut self, yaw: f32, pitch: f32) -> Self {
        let spec = self.spec.orbit.unwrap_or_default().with_angles(yaw, pitch);
        self.spec.orbit = Some(spec);
        self
    }

    /// Configures a damped interactive orbit camera from an explicit [`OrbitSpec`].
    #[must_use]
    pub fn orbit_with(mut self, spec: OrbitSpec) -> Self {
        self.spec.orbit = Some(spec);
        self
    }

    /// Overrides HDR [`PostProcessConfig`] for this 3D slot (`None` disables HDR post-processing
    /// on this slot).
    #[must_use]
    pub fn post_processing(mut self, config: Option<PostProcessConfig>) -> Self {
        self.spec.postfx_override = Some(config);
        self
    }

    /// Registers a one-time initialization callback run **once** when this 3D slot mounts.
    ///
    /// Populate static geometry, lights, environment presets, and keyed hierarchies here so
    /// subsequent frames incur zero work for static nodes.
    #[must_use]
    pub fn init(mut self, f: impl Fn(&mut Cx3d<'_>) + 'static) -> Self {
        self.spec.init = Some(Box::new(f));
        self
    }

    /// Registers an `O(k)` synchronization callback mutating only changing keyed nodes in place.
    ///
    /// Skipped completely on pure `.orbit(...)` camera drag and inertia frames when no Rune UI
    /// rebuild / state mutation occurred and the scene does not read `cx.time()`.
    #[must_use]
    pub fn sync(mut self, f: impl Fn(&S, &mut Cx3d<'_>) + 'static) -> Self {
        self.spec.sync = Some(Box::new(f));
        self
    }

    /// Registers a slot-level key-delegated click handler invoked when a 3D click hits a visible,
    /// pickable node.
    #[must_use]
    pub fn on_click(mut self, f: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.spec.on_click = Some(Rc::new(f));
        self
    }

    /// Registers a handler invoked when a 3D click ray misses all visible, pickable objects.
    #[must_use]
    pub fn on_background_click(mut self, f: impl Fn(&mut S, Ray) + 'static) -> Self {
        self.spec.on_background_click = Some(Rc::new(f));
        self
    }

    /// Registers a continuous slot-level hover handler invoked on pointer motion while hovering a
    /// visible, pickable 3D object.
    #[must_use]
    pub fn on_hover(mut self, f: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.spec.on_hover = Some(Rc::new(f));
        self
    }

    /// Registers a slot-level hover transition handler invoked only when the hovered 3D node
    /// changes (`Some(hit)` on enter/switch, `None` when leaving all pickable geometry).
    #[must_use]
    pub fn on_hover_change(mut self, f: impl Fn(&mut S, Option<HitEvent>) + 'static) -> Self {
        self.spec.on_hover_change = Some(Rc::new(f));
        self
    }
}

fn attach_retained_scene3d<S: 'static>(base: El, key: Key3d, scene: Scene3d<S>) -> (u32, El) {
    let slot = intern_slot_key(key.clone());
    let (has_hover, hover_observer_active) = register_slot_scene(slot, key, scene.spec);
    let cursor = if has_hover {
        Cursor::Pointer
    } else {
        Cursor::Grab
    };

    let mut configured = base.effect(slot).cursor(cursor);

    if hover_observer_active {
        configured = configured
            .on_pointer_move_any(move |p, tx| {
                tx.live_only();
                if p.w > 1.0 && p.h > 1.0 {
                    push_slot_input(
                        slot,
                        SlotInput::PointerMove {
                            x: p.x,
                            y: p.y,
                            w: p.w,
                            h: p.h,
                        },
                    );
                }
            })
            .on_hover_change_any(move |inside, tx| {
                tx.live_only();
                if !inside {
                    push_slot_input(slot, SlotInput::PointerLeave);
                }
            });
    }

    configured = configured
        .pointer_buttons([PointerButton::Secondary, PointerButton::Middle])
        .on_drag_any(move |d: &mut Drag, tx: &mut Tx| {
            tx.live_only();
            let mut state = GestureState::load(d);
            let is_pan = matches!(
                tx.button(),
                PointerButton::Secondary | PointerButton::Middle
            ) || tx.mods().shift;
            let event = match d.phase {
                Phase::Down => GestureEvent::Down {
                    pan: is_pan,
                    gizmo_claimed: false,
                },
                Phase::Move => GestureEvent::Move {
                    dx: d.dx,
                    dy: d.dy,
                    x: d.x,
                    y: d.y,
                    w: d.w,
                    h: d.h,
                    pan: is_pan,
                },
                Phase::Up => GestureEvent::Up {
                    dx: d.dx,
                    dy: d.dy,
                    x: d.x,
                    y: d.y,
                    w: d.w,
                    h: d.h,
                    cancelled: d.cancelled()
                        || tx.button() != PointerButton::Primary
                        || tx.mods().shift,
                },
            };
            let effect = step_gesture(&mut state, event, DEFAULT_CLICK_DRAG_THRESHOLD_PX);
            state.store(d);
            match effect {
                Some(GestureEffect::Orbit { dx, dy }) => {
                    push_slot_input(slot, SlotInput::Orbit { dx, dy });
                }
                Some(GestureEffect::Pan { dx, dy, h, .. }) => {
                    push_slot_input(
                        slot,
                        SlotInput::Pan {
                            dx,
                            dy,
                            viewport_h: h.max(1.0),
                        },
                    );
                }
                Some(GestureEffect::Click { x, y, w, h }) => {
                    push_slot_input(slot, SlotInput::Click { x, y, w, h });
                }
                Some(GestureEffect::GizmoMove { .. } | GestureEffect::GizmoEnd) | None => {}
            }
        })
        .on_wheel_handler(WheelHandler::any(move |ev, tx| {
            tx.live_only();
            let factor = (-ev.dy * DEFAULT_ZOOM_WHEEL_SENSITIVITY).exp();
            push_slot_input(slot, SlotInput::Zoom { factor });
            true
        }))
        .on_magnify_handler(MagnifyHandler::any(move |ev, tx| {
            tx.live_only();
            let factor = pinch_zoom_factor(ev.delta);
            if (factor - 1.0).abs() > f32::EPSILON {
                push_slot_input(slot, SlotInput::Zoom { factor });
            }
            true
        }));

    (slot, configured)
}

/// Extension trait allowing any [`rune::El`] to host a zero-allocation retained keyed 3D
/// [`Scene3d`] with automatic slot discovery, HDR post-processing, damped orbit/pan/zoom controls,
/// and key-delegated 3D hit-testing.
pub trait RelicElExt {
    /// Turns this Rune element into a retained keyed 3D viewport identified by `key`, configured
    /// via `.init(...)`, `.sync(...)`, `.orbit(...)`, `.post_processing(...)`, and key-delegated
    /// interaction handlers on [`Scene3d<S>`].
    #[must_use]
    fn with_scene3d<S: 'static>(
        self,
        key: impl Into<Key3d>,
        configure: impl FnOnce(Scene3d<S>) -> Scene3d<S>,
    ) -> El;

    /// Attaches an interactive damped [`relic::prelude::SpringCamera`] orbit framing `target` at
    /// `distance` world units to this 3D element (left-drag orbits, right/middle/Shift-drag pans,
    /// scroll wheel zooms).
    #[must_use]
    fn orbit(self, target: Vec3, distance: f32) -> El;

    /// Overrides HDR [`PostProcessConfig`] for the retained 3D scene attached to this element
    /// (`None` disables HDR post-processing on this slot).
    #[must_use]
    fn post_processing(self, config: Option<PostProcessConfig>) -> El;
}

impl RelicElExt for El {
    fn with_scene3d<S: 'static>(
        self,
        key: impl Into<Key3d>,
        configure: impl FnOnce(Scene3d<S>) -> Scene3d<S>,
    ) -> El {
        let configured_scene = configure(Scene3d::new());
        let (_, el) = attach_retained_scene3d(self, key.into(), configured_scene);
        el
    }

    fn orbit(self, target: Vec3, distance: f32) -> El {
        let spec = OrbitSpec::new(target, distance);
        self.effect_data([spec.target.x, spec.target.y, spec.target.z, spec.distance])
    }

    fn post_processing(self, config: Option<PostProcessConfig>) -> El {
        set_last_registered_slot_postfx(config);
        self
    }
}

/// Ergonomic standalone builder for a full-bleed (or custom-sized) retained 3D Rune viewport
/// created by [`canvas3d`].
///
/// Chain `.orbit(...)`, `.init(...)`, `.sync(...)`, `.on_click(...)`, `.child(...)`, and convert
/// into [`rune::El`] via [`Self::into_el`] or [`From<Canvas3d<S>>`].
pub struct Canvas3d<S: 'static = ()> {
    key: Key3d,
    scene: Scene3d<S>,
    el: El,
}

impl<S: 'static> fmt::Debug for Canvas3d<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Canvas3d")
            .field("key", &self.key)
            .field("scene", &self.scene)
            .finish_non_exhaustive()
    }
}

/// Creates a retained 3D viewport element (`.w_full().h_full()` by default) keyed by `key`.
pub fn canvas3d<S: 'static>(key: impl Into<Key3d>) -> Canvas3d<S> {
    let key3d = key.into();
    let default_el_key = format!("relic-canvas3d-{key3d:?}");
    Canvas3d {
        key: key3d,
        scene: Scene3d::new(),
        el: el().key(default_el_key).w_full().h_full(),
    }
}

impl<S: 'static> Canvas3d<S> {
    /// Configures a damped interactive [`relic::prelude::SpringCamera`] orbit around `target` at
    /// `distance` world units.
    #[must_use]
    pub fn orbit(mut self, target: Vec3, distance: f32) -> Self {
        self.scene = self.scene.orbit(target, distance);
        self
    }

    /// Customizes the initial `(yaw, pitch)` orbit angles in radians.
    #[must_use]
    pub fn orbit_angles(mut self, yaw: f32, pitch: f32) -> Self {
        self.scene = self.scene.orbit_angles(yaw, pitch);
        self
    }

    /// Configures a damped interactive orbit camera from an explicit [`OrbitSpec`].
    #[must_use]
    pub fn orbit_with(mut self, spec: OrbitSpec) -> Self {
        self.scene = self.scene.orbit_with(spec);
        self
    }

    /// Overrides HDR [`PostProcessConfig`] for this 3D canvas (`None` disables post-processing on
    /// this slot).
    #[must_use]
    pub fn post_processing(mut self, config: Option<PostProcessConfig>) -> Self {
        self.scene = self.scene.post_processing(config);
        self
    }

    /// Registers a one-time initialization callback run **once** when this canvas mounts.
    #[must_use]
    pub fn init(mut self, f: impl Fn(&mut Cx3d<'_>) + 'static) -> Self {
        self.scene = self.scene.init(f);
        self
    }

    /// Registers an `O(k)` state-synchronization callback mutating changing keyed nodes in place.
    #[must_use]
    pub fn sync(mut self, f: impl Fn(&S, &mut Cx3d<'_>) + 'static) -> Self {
        self.scene = self.scene.sync(f);
        self
    }

    /// Registers a slot-level key-delegated click handler.
    #[must_use]
    pub fn on_click(mut self, f: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.scene = self.scene.on_click(f);
        self
    }

    /// Registers a background-click handler fired when a click ray misses all 3D geometry.
    #[must_use]
    pub fn on_background_click(mut self, f: impl Fn(&mut S, Ray) + 'static) -> Self {
        self.scene = self.scene.on_background_click(f);
        self
    }

    /// Registers a continuous slot-level hover handler.
    #[must_use]
    pub fn on_hover(mut self, f: impl Fn(&mut S, HitEvent) + 'static) -> Self {
        self.scene = self.scene.on_hover(f);
        self
    }

    /// Registers a slot-level hover-change handler (`Some(hit)` on enter/switch, `None` on leave).
    #[must_use]
    pub fn on_hover_change(mut self, f: impl Fn(&mut S, Option<HitEvent>) + 'static) -> Self {
        self.scene = self.scene.on_hover_change(f);
        self
    }

    /// Overrides the Rune element key for layout queries and tests.
    #[must_use]
    pub fn key(mut self, key: impl Into<String>) -> Self {
        self.el = self.el.key(key.into());
        self
    }

    /// Expands width to `100%` of the parent container.
    #[must_use]
    pub fn w_full(mut self) -> Self {
        self.el = self.el.w_full();
        self
    }

    /// Expands height to `100%` of the parent container.
    #[must_use]
    pub fn h_full(mut self) -> Self {
        self.el = self.el.h_full();
        self
    }

    /// Sets explicit width in logical layout points.
    #[must_use]
    pub fn w(mut self, width: f32) -> Self {
        self.el = self.el.w(width);
        self
    }

    /// Sets explicit height in logical layout points.
    #[must_use]
    pub fn h(mut self, height: f32) -> Self {
        self.el = self.el.h(height);
        self
    }

    /// Sets explicit `(width, height)` in logical layout points.
    #[must_use]
    pub fn size(mut self, width: f32, height: f32) -> Self {
        self.el = self.el.size(width, height);
        self
    }

    /// Sets flex grow factor within a `row()` or `col()`.
    #[must_use]
    pub fn grow(mut self, factor: f32) -> Self {
        self.el = self.el.grow(factor);
        self
    }

    /// Applies rounded corner clipping (`radius` in logical points) to the 3D viewport and its
    /// overlay children.
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        self.el = self.el.radius(radius);
        self
    }

    /// Strokes a border around the 3D viewport.
    #[must_use]
    pub fn border(mut self, width: f32, color: Color) -> Self {
        self.el = self.el.border(width, color);
        self
    }

    /// Appends a 2D Rune overlay child rendered above the 3D viewport.
    #[must_use]
    pub fn child(mut self, child: El) -> Self {
        self.el = self.el.child(child);
        self
    }

    /// Appends an iterator of 2D Rune overlay children rendered above the 3D viewport.
    #[must_use]
    pub fn children(mut self, children: impl IntoIterator<Item = El>) -> Self {
        self.el = self.el.children(children);
        self
    }

    /// Finalizes and registers the retained 3D slot, returning a [`rune::El`].
    #[inline]
    #[must_use]
    pub fn into_el(self) -> El {
        let (_, configured) = attach_retained_scene3d(self.el, self.key, self.scene);
        configured
    }
}

impl<S: 'static> From<Canvas3d<S>> for El {
    #[inline]
    fn from(canvas: Canvas3d<S>) -> Self {
        canvas.into_el()
    }
}

type HoverLocalFn<S> = Box<dyn Fn(&mut S, f32, f32, f32, f32)>;
type ClickLocalFn<S> = Box<dyn Fn(&mut S, f32, f32, f32, f32)>;
type OrbitDragFn<S> = Box<dyn Fn(&mut S, f32, f32)>;
type PanDragFn<S> = Box<dyn Fn(&mut S, f32, f32, f32, f32)>;
type PanPredFn<S> = Box<dyn Fn(&S) -> bool>;
type ZoomFactorFn<S> = Box<dyn Fn(&mut S, f32)>;
type GizmoBeginFn<S> = Box<dyn Fn(&mut S, f32, f32, f32, f32) -> bool>;
type GizmoUpdateFn<S> = Box<dyn Fn(&mut S, f32, f32, f32, f32)>;
type GizmoEndFn<S> = Box<dyn Fn(&mut S)>;

/// Synchronous pointer, orbit, pan, wheel, and 3D gizmo input controller for an explicit retained
/// or GPU-compute `rune::effect(slot)` viewport rendered through [`crate::RelicConfig::on_frame`].
///
/// Tracks per-gesture drag deltas and active gizmo capture internally via Rune's gesture scratch
/// storage so `AppState` never needs `last_drag` or `gizmo_dragging` fields.
pub struct ViewportSlot<S: 'static> {
    slot: u32,
    key: String,
    size: Option<(f32, f32)>,
    hovered: bool,
    click_drag_threshold: f32,
    zoom_sensitivity: f32,
    on_hover_local: Option<HoverLocalFn<S>>,
    on_click_local: Option<ClickLocalFn<S>>,
    on_orbit_drag: Option<OrbitDragFn<S>>,
    on_pan_drag: Option<PanDragFn<S>>,
    pan_when: Option<PanPredFn<S>>,
    on_zoom_factor: Option<ZoomFactorFn<S>>,
    gizmo_begin: Option<GizmoBeginFn<S>>,
    gizmo_update: Option<GizmoUpdateFn<S>>,
    gizmo_end: Option<GizmoEndFn<S>>,
}

impl<S: 'static> fmt::Debug for ViewportSlot<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ViewportSlot")
            .field("slot", &self.slot)
            .field("key", &self.key)
            .field("size", &self.size)
            .field("hovered", &self.hovered)
            .finish_non_exhaustive()
    }
}

/// Creates a retained/custom 3D viewport builder bound to `rune::effect(slot)`.
pub fn viewport_slot<S: 'static>(slot: u32) -> ViewportSlot<S> {
    ViewportSlot {
        slot,
        key: format!("relic-viewport-{slot}"),
        size: None,
        hovered: false,
        click_drag_threshold: DEFAULT_CLICK_DRAG_THRESHOLD_PX,
        zoom_sensitivity: DEFAULT_ZOOM_WHEEL_SENSITIVITY,
        on_hover_local: None,
        on_click_local: None,
        on_orbit_drag: None,
        on_pan_drag: None,
        pan_when: None,
        on_zoom_factor: None,
        gizmo_begin: None,
        gizmo_update: None,
        gizmo_end: None,
    }
}

impl<S: 'static> ViewportSlot<S> {
    /// Sets the Rune element key (defaults to `"relic-viewport-{slot}"`).
    #[must_use]
    pub fn key(mut self, key: impl Into<String>) -> Self {
        self.key = key.into();
        self
    }

    /// Overrides the default `.w_full().h_full()` sizing with explicit `(width, height)` points.
    #[must_use]
    pub fn size(mut self, width: f32, height: f32) -> Self {
        self.size = Some((width, height));
        self
    }

    /// Switches the cursor between [`Cursor::Pointer`] (`true`) and [`Cursor::Grab`] (`false`).
    #[must_use]
    pub fn hovered(mut self, hovered: bool) -> Self {
        self.hovered = hovered;
        self
    }

    /// Customizes the maximum pointer travel in points treated as a 3D click (`5.0` by default).
    #[must_use]
    pub fn click_drag_threshold(mut self, px: f32) -> Self {
        if px.is_finite() && px >= 0.0 {
            self.click_drag_threshold = px;
        }
        self
    }

    /// Customizes exponential scroll-wheel zoom sensitivity (`0.0018` by default).
    #[must_use]
    pub fn zoom_sensitivity(mut self, sensitivity: f32) -> Self {
        if sensitivity.is_finite() && sensitivity > 0.0 {
            self.zoom_sensitivity = sensitivity;
        }
        self
    }

    /// Registers a local pointer-move callback `(state, x, y, width, height)`.
    #[must_use]
    pub fn on_hover_local(
        mut self,
        handler: impl Fn(&mut S, f32, f32, f32, f32) + 'static,
    ) -> Self {
        self.on_hover_local = Some(Box::new(handler));
        self
    }

    /// Registers a 3D click callback `(state, x, y, width, height)` fired when primary pointer
    /// travel stays under [`Self::click_drag_threshold`].
    #[must_use]
    pub fn on_click_local(
        mut self,
        handler: impl Fn(&mut S, f32, f32, f32, f32) + 'static,
    ) -> Self {
        self.on_click_local = Some(Box::new(handler));
        self
    }

    /// Registers an incremental per-frame orbit drag callback `(state, frame_dx, frame_dy)`.
    #[must_use]
    pub fn on_orbit_drag(mut self, handler: impl Fn(&mut S, f32, f32) + 'static) -> Self {
        self.on_orbit_drag = Some(Box::new(handler));
        self
    }

    /// Registers an incremental per-frame pan drag callback `(state, frame_dx, frame_dy, w, h)`
    /// invoked on right/middle-button drags or when [`Self::pan_when`] returns `true`.
    #[must_use]
    pub fn on_pan_drag(mut self, handler: impl Fn(&mut S, f32, f32, f32, f32) + 'static) -> Self {
        self.on_pan_drag = Some(Box::new(handler));
        self
    }

    /// Predicate routing primary-button drags to [`Self::on_pan_drag`] instead of
    /// [`Self::on_orbit_drag`] (for example when a keyboard pan-mode toggle is active).
    #[must_use]
    pub fn pan_when(mut self, predicate: impl Fn(&S) -> bool + 'static) -> Self {
        self.pan_when = Some(Box::new(predicate));
        self
    }

    /// Registers a zoom callback `(state, zoom_factor)` for the scroll wheel (exponential in the
    /// wheel delta) and for a trackpad or touchscreen pinch. A factor below one zooms in.
    #[must_use]
    pub fn on_zoom_factor(mut self, handler: impl Fn(&mut S, f32) + 'static) -> Self {
        self.on_zoom_factor = Some(Box::new(handler));
        self
    }

    /// Attaches a 3D gizmo drag interceptor (`TransformControls` integration): when `begin` returns
    /// `true` on `Phase::Down`, subsequent `Phase::Move` events invoke `update` instead of orbiting
    /// or panning the camera, and `Phase::Up` invokes `end` without firing [`Self::on_click_local`].
    #[must_use]
    pub fn gizmo_interceptor(
        mut self,
        begin: impl Fn(&mut S, f32, f32, f32, f32) -> bool + 'static,
        update: impl Fn(&mut S, f32, f32, f32, f32) + 'static,
        end: impl Fn(&mut S) + 'static,
    ) -> Self {
        self.gizmo_begin = Some(Box::new(begin));
        self.gizmo_update = Some(Box::new(update));
        self.gizmo_end = Some(Box::new(end));
        self
    }

    /// Builds the configured [`rune::El`].
    #[must_use]
    pub fn build(self) -> El {
        let base = match self.size {
            Some((w, h)) => rune::effect(self.slot).key(self.key).size(w, h),
            None => rune::effect(self.slot).key(self.key).w_full().h_full(),
        };
        let mut out = base
            .cursor(if self.hovered {
                Cursor::Pointer
            } else {
                Cursor::Grab
            })
            .pointer_buttons([PointerButton::Secondary, PointerButton::Middle]);

        if let Some(hover_fn) = self.on_hover_local {
            out = out.on_pointer_move_local(move |s: &mut S, p, _tx| {
                hover_fn(s, p.x, p.y, p.w, p.h);
            });
        }

        let click_threshold = self.click_drag_threshold;
        let on_click = self.on_click_local;
        let on_orbit = self.on_orbit_drag;
        let on_pan = self.on_pan_drag;
        let pan_when = self.pan_when;
        let gizmo_begin = self.gizmo_begin;
        let gizmo_update = self.gizmo_update;
        let gizmo_end = self.gizmo_end;

        out = out.on_drag(move |s: &mut S, d: &mut Drag, tx: &mut Tx| {
            let mut state = GestureState::load(d);
            let secondary = matches!(
                tx.button(),
                PointerButton::Secondary | PointerButton::Middle
            );
            let use_pan = secondary || pan_when.as_ref().is_some_and(|pred| pred(s));
            let event = match d.phase {
                Phase::Down => {
                    let gizmo_claimed = !use_pan
                        && d.w > 1.0
                        && d.h > 1.0
                        && gizmo_begin
                            .as_ref()
                            .is_some_and(|begin| begin(s, d.x, d.y, d.w, d.h));
                    GestureEvent::Down {
                        pan: use_pan,
                        gizmo_claimed,
                    }
                }
                Phase::Move => GestureEvent::Move {
                    dx: d.dx,
                    dy: d.dy,
                    x: d.x,
                    y: d.y,
                    w: d.w,
                    h: d.h,
                    pan: use_pan,
                },
                Phase::Up => GestureEvent::Up {
                    dx: d.dx,
                    dy: d.dy,
                    x: d.x,
                    y: d.y,
                    w: d.w,
                    h: d.h,
                    cancelled: d.cancelled() || tx.button() != PointerButton::Primary,
                },
            };
            let effect = step_gesture(&mut state, event, click_threshold);
            state.store(d);
            match effect {
                Some(GestureEffect::GizmoMove { x, y, w, h }) => {
                    if let Some(update) = &gizmo_update {
                        update(s, x, y, w, h);
                    }
                }
                Some(GestureEffect::GizmoEnd) => {
                    if let Some(end) = &gizmo_end {
                        end(s);
                    }
                }
                Some(GestureEffect::Pan { dx, dy, w, h }) => {
                    if let Some(pan) = &on_pan {
                        pan(s, dx, dy, w, h);
                    }
                }
                Some(GestureEffect::Orbit { dx, dy }) => {
                    if let Some(orbit) = &on_orbit {
                        orbit(s, dx, dy);
                    }
                }
                Some(GestureEffect::Click { x, y, w, h }) => {
                    if let Some(click) = &on_click {
                        click(s, x, y, w, h);
                    }
                }
                None => {}
            }
        });

        if let Some(zoom_fn) = self.on_zoom_factor {
            let zoom_fn = Rc::new(zoom_fn);
            let pinch_fn = Rc::clone(&zoom_fn);
            let zoom_sens = self.zoom_sensitivity;
            out = out
                .on_wheel_handler(WheelHandler::new(move |s: &mut S, ev, _| {
                    let factor = (-ev.dy * zoom_sens).exp();
                    zoom_fn(s, factor);
                    true
                }))
                .on_magnify_handler(MagnifyHandler::new(move |s: &mut S, ev, _| {
                    pinch_fn(s, pinch_zoom_factor(ev.delta));
                    true
                }));
        }

        out
    }

    /// Alias for [`Self::build`].
    #[inline]
    #[must_use]
    pub fn into_el(self) -> El {
        self.build()
    }
}

impl<S: 'static> From<ViewportSlot<S>> for El {
    #[inline]
    fn from(slot: ViewportSlot<S>) -> Self {
        slot.build()
    }
}

/// Absorbs pointer move, drag, scroll-wheel, and pinch-magnify events on a floating 2D Rune HUD
/// panel so pointer interaction never falls through to orbit, pan, zoom, or hover the 3D scene
/// behind it.
///
/// State-independent: works in any `App<S>` without generic type annotations, and marks every
/// absorbed event `live_only` so hovering, dragging, or scrolling over a HUD panel never triggers
/// unnecessary 2D UI tree rebuilds.
#[must_use]
pub fn occlude_orbit(panel: El) -> El {
    panel
        .on_pointer_move_any(|_p, tx| {
            tx.live_only();
            broadcast_occluder_hover_clear();
        })
        .on_drag_any(|_d, tx| tx.live_only())
        .on_wheel_handler(WheelHandler::any(|_ev, tx| {
            tx.live_only();
            true
        }))
        .on_magnify_handler(MagnifyHandler::any(|_ev, tx| {
            tx.live_only();
            true
        }))
}

/// Like [`occlude_orbit`], additionally running `on_occlude(state)` once when the pointer enters
/// `panel` (useful for clearing custom hover fields in retained scenes) while keeping subsequent
/// pointer moves, drags, wheel scrolls, and pinch gestures `live_only` with zero UI rebuilds.
#[must_use]
pub fn occlude_orbit_and_hover<S: 'static>(panel: El, on_occlude: impl Fn(&mut S) + 'static) -> El {
    panel
        .on_hover_change(move |s: &mut S, inside, tx| {
            if inside {
                broadcast_occluder_hover_clear();
                on_occlude(s);
            } else {
                tx.live_only();
            }
        })
        .on_pointer_move_any(|_p, tx| {
            tx.live_only();
            broadcast_occluder_hover_clear();
        })
        .on_drag_any(|_d, tx| tx.live_only())
        .on_wheel_handler(WheelHandler::any(|_ev, tx| {
            tx.live_only();
            true
        }))
        .on_magnify_handler(MagnifyHandler::any(|_ev, tx| {
            tx.live_only();
            true
        }))
}

/// Positions a 2D Rune HUD element at `(proj.screen[0] + offset[0], proj.screen[1] + offset[1])`
/// when `anchor` is `Some(proj)`, returning `None` when the 3D anchor is offscreen or behind the
/// camera.
#[inline]
pub fn anchor_pin(
    anchor: Option<AnchorProjection>,
    offset: [f32; 2],
    build: impl FnOnce(AnchorProjection) -> El,
) -> Option<El> {
    let proj = anchor?;
    Some(
        build(proj)
            .motion(rune::Spring::NONE)
            .absolute(proj.screen[0] + offset[0], proj.screen[1] + offset[1]),
    )
}

/// Precomputed 256-entry sRGB-to-linear LUT matching `rune::theme::srgb_decode` for all 8-bit
/// channel values, avoiding three `powf(2.4)` calls per [`rune_srgb_color`] invocation.
static SRGB_U8_TO_LINEAR: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_decode(i as f32 / 255.0)));

/// Converts an sRGB `0xRRGGBB` hex literal and `alpha` (`0.0..=1.0`) into a linearized
/// [`rune::Color`].
#[inline]
pub fn rune_srgb_color(hex_srgb: u32, alpha: f32) -> Color {
    let lut = &*SRGB_U8_TO_LINEAR;
    let r = lut[((hex_srgb >> 16) & 0xff) as usize];
    let g = lut[((hex_srgb >> 8) & 0xff) as usize];
    let b = lut[(hex_srgb & 0xff) as usize];
    let a = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        1.0
    };
    Color { r, g, b, a }
}

#[cfg(test)]
mod tests {
    use super::pinch_zoom_factor;

    #[test]
    fn pinching_out_zooms_in_and_a_degenerate_pinch_does_nothing() {
        assert_eq!(pinch_zoom_factor(0.0), 1.0);
        assert!(
            pinch_zoom_factor(0.25) < 1.0,
            "spreading the fingers moves the camera in"
        );
        assert!(pinch_zoom_factor(-0.25) > 1.0);
        let round_trip = pinch_zoom_factor(1.0) * pinch_zoom_factor(-0.5);
        assert!(
            (round_trip - 1.0).abs() < 1e-6,
            "doubling then halving returns to the start"
        );
        for bad in [-1.0, -3.0, f32::NAN, f32::INFINITY] {
            assert_eq!(pinch_zoom_factor(bad), 1.0);
        }
    }
}
