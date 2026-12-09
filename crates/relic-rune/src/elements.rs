//! Modifier trait ([`RelicElExt`]), declarative [`Canvas3d`] builder ([`canvas3d`]), retained
//! [`ViewportSlot`] controls ([`viewport_slot`]), and 2D-over-3D HUD helpers ([`occlude_orbit`],
//! [`anchor_pin`], [`rune_srgb_color`]).

use std::fmt;

use relic::prelude::{
    AnchorProjection, Cx3d, Key3d, OrbitSpec, PostProcessConfig, SceneView, Vec3,
};
use rune::theme::srgb_decode;
use rune::{Color, Cursor, Drag, El, Phase, PointerButton, Tx, WheelHandler, el};

use crate::mailbox::{
    SlotInput, broadcast_occluder_hover_clear, intern_slot_key, push_slot_input,
    register_slot_builder, set_last_registered_slot_postfx, set_slot_canvas_orbit,
    set_slot_postfx_override,
};

/// Maximum pointer travel in logical points between `Phase::Down` and `Phase::Up` treated as a 3D
/// click rather than a camera orbit/pan gesture.
pub const DEFAULT_CLICK_DRAG_THRESHOLD_PX: f32 = 5.0;

/// Radians of camera yaw/pitch rotation per logical point of pointer drag.
pub const DEFAULT_ORBIT_SENSITIVITY: f32 = 0.0072;

/// Exponential scroll-wheel zoom sensitivity (`factor = (-dy * sensitivity).exp()`).
pub const DEFAULT_ZOOM_WHEEL_SENSITIVITY: f32 = 0.0018;

fn attach_declarative_scene3d<S: 'static>(
    base: El,
    key: Key3d,
    build: impl Fn(&S, &mut Cx3d<'_>) -> SceneView<S> + 'static,
) -> (u32, El) {
    let slot = intern_slot_key(key.clone());
    let has_hover = register_slot_builder(slot, key, Box::new(build));
    let cursor = if has_hover {
        Cursor::Pointer
    } else {
        Cursor::Grab
    };

    let configured = base
        .effect(slot)
        .cursor(cursor)
        .on_pointer_move_any(move |p, _tx| {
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
        .on_hover_change_any(move |inside, _tx| {
            if !inside {
                push_slot_input(slot, SlotInput::PointerLeave);
            }
        })
        .pointer_buttons([PointerButton::Secondary, PointerButton::Middle])
        .on_drag_any(move |d: &mut Drag, tx: &mut Tx| match d.phase {
            Phase::Down => {
                d.set_data_xy([0.0, 0.0]);
            }
            Phase::Move => {
                let [prev_dx, prev_dy] = d.data_xy();
                let frame_dx = d.dx - prev_dx;
                let frame_dy = d.dy - prev_dy;
                d.set_data_xy([d.dx, d.dy]);
                if frame_dx == 0.0 && frame_dy == 0.0 {
                    return;
                }
                let is_pan = matches!(
                    tx.button(),
                    PointerButton::Secondary | PointerButton::Middle
                ) || tx.mods().shift;
                if is_pan {
                    push_slot_input(
                        slot,
                        SlotInput::Pan {
                            dx: frame_dx,
                            dy: frame_dy,
                            viewport_h: d.h.max(1.0),
                        },
                    );
                } else {
                    push_slot_input(
                        slot,
                        SlotInput::Orbit {
                            dx: frame_dx,
                            dy: frame_dy,
                        },
                    );
                }
            }
            Phase::Up => {
                if !d.cancelled()
                    && tx.button() == PointerButton::Primary
                    && !tx.mods().shift
                    && d.dx.hypot(d.dy) < DEFAULT_CLICK_DRAG_THRESHOLD_PX
                    && d.w > 1.0
                    && d.h > 1.0
                {
                    push_slot_input(
                        slot,
                        SlotInput::Click {
                            x: d.x,
                            y: d.y,
                            w: d.w,
                            h: d.h,
                        },
                    );
                }
            }
        })
        .on_wheel_handler(WheelHandler::any(move |ev, _tx| {
            let factor = (-ev.dy * DEFAULT_ZOOM_WHEEL_SENSITIVITY).exp();
            push_slot_input(slot, SlotInput::Zoom { factor });
            true
        }));

    (slot, configured)
}

/// Extension trait allowing any [`rune::El`] to host a declarative 3D [`SceneView`] with automatic
/// slot discovery, HDR post-processing, damped orbit/pan/zoom controls, and 3D hit-testing.
pub trait RelicElExt {
    /// Turns this Rune element into a declarative 3D viewport identified by `key`, reconciled each
    /// frame from `build(&S, &mut Cx3d) -> SceneView<S>`.
    ///
    /// Multiple `.with_scene3d(...)` elements can be mounted simultaneously inside split panes,
    /// grids, or floating cards with zero manual effect-slot numbering.
    #[must_use]
    fn with_scene3d<S: 'static>(
        self,
        key: impl Into<Key3d>,
        build: impl Fn(&S, &mut Cx3d<'_>) -> SceneView<S> + 'static,
    ) -> El;

    /// Attaches an interactive damped [`relic::prelude::SpringCamera`] orbit framing `target` at
    /// `distance` world units to this 3D element (left-drag orbits, right/middle/Shift-drag pans,
    /// scroll wheel zooms).
    #[must_use]
    fn orbit(self, target: Vec3, distance: f32) -> El;

    /// Overrides HDR [`PostProcessConfig`] for the declarative 3D scene attached to this element
    /// (`None` disables HDR post-processing on this slot).
    #[must_use]
    fn post_processing(self, config: Option<PostProcessConfig>) -> El;
}

impl RelicElExt for El {
    fn with_scene3d<S: 'static>(
        self,
        key: impl Into<Key3d>,
        build: impl Fn(&S, &mut Cx3d<'_>) -> SceneView<S> + 'static,
    ) -> El {
        let (_, configured) = attach_declarative_scene3d(self, key.into(), build);
        configured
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

/// Ergonomic builder for a full-bleed (or custom-sized) declarative 3D Rune viewport created by
/// [`canvas3d`].
///
/// Converts directly into [`rune::El`] via [`Self::into_el`] or [`From<Canvas3d>`].
pub struct Canvas3d {
    slot: u32,
    orbit: Option<OrbitSpec>,
    el: El,
}

impl fmt::Debug for Canvas3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Canvas3d")
            .field("slot", &self.slot)
            .field("orbit", &self.orbit)
            .finish_non_exhaustive()
    }
}

/// Creates a declarative 3D viewport element (`.w_full().h_full()` by default) keyed by `key` and
/// driven by `build(&S, &mut Cx3d) -> SceneView<S>`.
pub fn canvas3d<S: 'static>(
    key: impl Into<Key3d>,
    build: impl Fn(&S, &mut Cx3d<'_>) -> SceneView<S> + 'static,
) -> Canvas3d {
    let key3d = key.into();
    let default_el_key = format!("relic-canvas3d-{key3d:?}");
    let base = el().key(default_el_key).w_full().h_full();
    let (slot, configured) = attach_declarative_scene3d(base, key3d, build);
    Canvas3d {
        slot,
        orbit: None,
        el: configured,
    }
}

impl Canvas3d {
    /// Configures a damped interactive [`relic::prelude::SpringCamera`] orbit around `target` at
    /// `distance` world units.
    #[must_use]
    pub fn orbit(mut self, target: Vec3, distance: f32) -> Self {
        let mut spec = OrbitSpec::new(target, distance);
        if let Some(prev) = self.orbit {
            spec = spec
                .with_angles(prev.yaw, prev.pitch)
                .with_fov_y(prev.fov_y);
        }
        self.orbit = Some(spec);
        set_slot_canvas_orbit(self.slot, spec);
        self
    }

    /// Customizes the initial `(yaw, pitch)` orbit angles in radians.
    #[must_use]
    pub fn orbit_angles(mut self, yaw: f32, pitch: f32) -> Self {
        let spec = self.orbit.unwrap_or_default().with_angles(yaw, pitch);
        self.orbit = Some(spec);
        set_slot_canvas_orbit(self.slot, spec);
        self
    }

    /// Configures a damped interactive orbit camera from an explicit [`OrbitSpec`].
    #[must_use]
    pub fn orbit_with(mut self, spec: OrbitSpec) -> Self {
        self.orbit = Some(spec);
        set_slot_canvas_orbit(self.slot, spec);
        self
    }

    /// Overrides HDR [`PostProcessConfig`] for this 3D canvas (`None` disables post-processing on
    /// this slot).
    #[must_use]
    pub fn post_processing(self, config: Option<PostProcessConfig>) -> Self {
        set_slot_postfx_override(self.slot, config);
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

    /// Finalizes into a [`rune::El`].
    #[inline]
    #[must_use]
    pub fn into_el(self) -> El {
        self.el
    }
}

impl From<Canvas3d> for El {
    #[inline]
    fn from(canvas: Canvas3d) -> Self {
        canvas.el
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

    /// Registers an exponential wheel-zoom callback `(state, zoom_factor)`.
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

        out = out.on_drag(move |s: &mut S, d: &mut Drag, tx: &mut Tx| match d.phase {
            Phase::Down => {
                d.set_data_xy([0.0, 0.0]);
                d.data = 0.0;
                let secondary = matches!(
                    tx.button(),
                    PointerButton::Secondary | PointerButton::Middle
                );
                let in_pan = secondary || pan_when.as_ref().is_some_and(|pred| pred(s));
                if !in_pan
                    && d.w > 1.0
                    && d.h > 1.0
                    && let Some(begin) = &gizmo_begin
                    && begin(s, d.x, d.y, d.w, d.h)
                {
                    d.data = 1.0;
                }
            }
            Phase::Move => {
                let [prev_dx, prev_dy] = d.data_xy();
                let frame_dx = d.dx - prev_dx;
                let frame_dy = d.dy - prev_dy;
                d.set_data_xy([d.dx, d.dy]);

                if d.data > 0.5 {
                    if d.w > 1.0
                        && d.h > 1.0
                        && let Some(update) = &gizmo_update
                    {
                        update(s, d.x, d.y, d.w, d.h);
                    }
                    return;
                }

                let secondary = matches!(
                    tx.button(),
                    PointerButton::Secondary | PointerButton::Middle
                );
                let use_pan = secondary || pan_when.as_ref().is_some_and(|pred| pred(s));
                if use_pan {
                    if let Some(pan) = &on_pan {
                        pan(s, frame_dx, frame_dy, d.w, d.h);
                    }
                } else if let Some(orbit) = &on_orbit {
                    orbit(s, frame_dx, frame_dy);
                }
            }
            Phase::Up => {
                if d.data > 0.5 {
                    d.data = 0.0;
                    if let Some(end) = &gizmo_end {
                        end(s);
                    }
                } else if !d.cancelled()
                    && tx.button() == PointerButton::Primary
                    && d.dx.hypot(d.dy) < click_threshold
                    && d.w > 1.0
                    && d.h > 1.0
                    && let Some(click) = &on_click
                {
                    click(s, d.x, d.y, d.w, d.h);
                }
            }
        });

        if let Some(zoom_fn) = self.on_zoom_factor {
            let zoom_sens = self.zoom_sensitivity;
            out = out.on_wheel_handler(WheelHandler::new(move |s: &mut S, ev, _| {
                let factor = (-ev.dy * zoom_sens).exp();
                zoom_fn(s, factor);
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

/// Absorbs pointer move, drag, and scroll-wheel events on a floating 2D Rune HUD panel so pointer
/// interaction never falls through to orbit, pan, zoom, or hover the 3D scene behind it.
///
/// State-independent: works in any `App<S>` without generic type annotations.
#[must_use]
pub fn occlude_orbit(panel: El) -> El {
    panel
        .on_pointer_move_any(|_p, _tx| broadcast_occluder_hover_clear())
        .on_drag_any(|_d, _tx| {})
        .on_wheel_handler(WheelHandler::any(|_ev, _tx| true))
}

/// Like [`occlude_orbit`], additionally running `on_occlude(state)` when the pointer moves onto
/// `panel` (useful for clearing custom hover fields in retained scenes).
#[must_use]
pub fn occlude_orbit_and_hover<S: 'static>(panel: El, on_occlude: impl Fn(&mut S) + 'static) -> El {
    panel
        .on_pointer_move_local(move |s: &mut S, _p, _tx| {
            broadcast_occluder_hover_clear();
            on_occlude(s);
        })
        .on_drag_any(|_d, _tx| {})
        .on_wheel_handler(WheelHandler::any(|_ev, _tx| true))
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
    Some(build(proj).absolute(proj.screen[0] + offset[0], proj.screen[1] + offset[1]))
}

/// Converts an sRGB `0xRRGGBB` hex literal and `alpha` (`0.0..=1.0`) into a linearized
/// [`rune::Color`].
#[inline]
pub fn rune_srgb_color(hex_srgb: u32, alpha: f32) -> Color {
    let r = ((hex_srgb >> 16) & 0xff) as f32 / 255.0;
    let g = ((hex_srgb >> 8) & 0xff) as f32 / 255.0;
    let b = (hex_srgb & 0xff) as f32 / 255.0;
    let a = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        1.0
    };
    Color {
        r: srgb_decode(r),
        g: srgb_decode(g),
        b: srgb_decode(b),
        a,
    }
}
