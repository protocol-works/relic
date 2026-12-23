//! The studio's HUD over the full-bleed 3D viewport, in two layouts.
//!
//! A wide window keeps everything on screen: the scene menu on the left, the scene's card on
//! the right, the top bar and the dock. A phone-sized window ([`HudLayout::Compact`]) keeps
//! the view clear instead: the menu, the card and the quality pane open one at a time from a
//! row of chips, scroll when they are taller than the screen, and the dock drops its keycaps.

use super::*;

/// Duration (seconds) of the open/close transition for the Scene Picker Overlay and Inspector.
const PANEL_ANIM_DURATION: f32 = 0.20;

/// Deterministic `dt`-stepped open/close transition (`0.0` = hidden, `1.0` = open) that settles
/// strictly to `0.0` or `1.0` so idle GPU usage returns to `0%` (`is_animating() == false`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PanelAnim {
    progress: f32,
}

impl PanelAnim {
    /// Creates an animation settled at `open` (`1.0` if true, `0.0` if false).
    pub(crate) const fn settled(open: bool) -> Self {
        Self {
            progress: if open { 1.0 } else { 0.0 },
        }
    }

    /// Snaps immediately to `open` (used by `--panel` startup and headless snaps).
    pub(crate) fn snap(&mut self, open: bool) {
        self.progress = if open { 1.0 } else { 0.0 };
    }

    /// Advances `progress` smoothly toward `open` by `dt` seconds.
    pub(crate) fn step(&mut self, dt: f32, open: bool) {
        let target = if open { 1.0 } else { 0.0 };
        let delta = dt.max(0.0) / PANEL_ANIM_DURATION;
        if self.progress < target {
            self.progress = (self.progress + delta).min(target);
        } else if self.progress > target {
            self.progress = (self.progress - delta).max(target);
        }
    }

    /// Whether the transition is still in flight toward `open`.
    pub(crate) fn is_animating(&self, open: bool) -> bool {
        let target = if open { 1.0 } else { 0.0 };
        (self.progress - target).abs() > 1e-4
    }

    /// Whether the panel should be mounted in the UI tree (either open or still fading out).
    pub(crate) fn is_visible(&self, open: bool) -> bool {
        open || self.progress > 1e-4
    }

    /// Smoothstep-eased opacity (`0.0..=1.0`).
    pub(crate) fn eased(&self) -> f32 {
        let p = self.progress.clamp(0.0, 1.0);
        p * p * (3.0 - 2.0 * p)
    }
}

/// Occludes 3D hover, drag-orbit, and pinch-zoom on a panel that contains (or is) a Rune
/// `.scroll(ScrollSpec)` viewport, without attaching an outer `on_wheel_handler` that would
/// intercept wheel events before Rune's built-in scroll container handles them.
pub(crate) fn occlude_3d_scrollable(panel: El) -> El {
    panel
        .on_hover_change(|s: &mut AppState, inside, tx| {
            if inside {
                s.clear_hover();
            } else {
                tx.live_only();
            }
        })
        .on_pointer_move_any(|_p, tx| tx.live_only())
        .on_drag_any(|_d, tx| tx.live_only())
        .on_magnify_handler(rune::MagnifyHandler::any(|_ev, tx| {
            tx.live_only();
            true
        }))
}

/// The panel the user opened. A wide window always shows the scene menu and the scene's card,
/// so only `Settings` changes what it draws; a compact window draws exactly the open panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HudPanel {
    #[default]
    Closed,
    Scenes,
    Controls,
    Settings,
}

impl HudPanel {
    /// The panel after its chip or button was pressed: `target`, or closed if it was open.
    pub(crate) fn toggled(self, target: Self) -> Self {
        if self == target { Self::Closed } else { target }
    }

    /// Reads a `--panel` value.
    pub(crate) fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "scenes" => Some(Self::Scenes),
            "controls" => Some(Self::Controls),
            "settings" | "quality" => Some(Self::Settings),
            "none" | "closed" => Some(Self::Closed),
            _ => None,
        }
    }
}

/// Which arrangement of the HUD a window gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HudLayout {
    Wide,
    Compact,
}

impl HudLayout {
    /// Compact when the menu and a card side by side would leave little of the view (a phone
    /// upright, a small tablet) or when cards would not fit the height (a phone on its side).
    pub(crate) fn for_window(width: f32, height: f32) -> Self {
        if width < 860.0 || height < 560.0 {
            Self::Compact
        } else {
            Self::Wide
        }
    }

    const fn compact(self) -> bool {
        matches!(self, Self::Compact)
    }
}

fn glass_bg() -> Color {
    ui_color(0x0a0c10, 0.78)
}

fn glass_border() -> Color {
    ui_color(0xffe8af, 0.16)
}

fn hairline() -> Color {
    ui_color(0xffffff, 0.11)
}

fn viewport_el(s: &AppState) -> El {
    viewport_slot::<AppState>(RELIC_SLOT)
        .key(VIEWPORT_KEY)
        .hovered(s.hovered_node.is_some())
        .click_drag_threshold(CLICK_DRAG_THRESHOLD_PX)
        .on_hover_local(|s, x, y, w, h| s.update_hover(x, y, w, h))
        .on_click_local(|s, x, y, w, h| {
            let _ = s.click_at(x, y, w, h);
        })
        .on_orbit_drag(|s, dx, dy| s.orbit_drag(dx, dy))
        .on_pan_drag(|s, dx, dy, w, h| s.pan_drag(dx, dy, w, h))
        .pan_when(|s| s.pan_mode)
        .on_zoom_factor(|s, factor| s.zoom_wheel(factor))
        .gizmo_interceptor(
            |s, x, y, w, h| {
                s.viewport_size = [w, h];
                if s.scene == SceneKind::Tier3Studio {
                    let cam = s.camera(w / h);
                    let ray = cam.screen_ray(x, y, w, h);
                    s.tier3.begin_gizmo_drag(&ray, &cam)
                } else {
                    false
                }
            },
            |s, x, y, w, h| {
                let cam = s.camera(w / h);
                let ray = cam.screen_ray(x, y, w, h);
                let _ = s.tier3.update_gizmo_drag(&ray, &cam);
            },
            |s| {
                let _ = s.tier3.end_gizmo_drag();
            },
        )
        .build()
}

fn brand_pill(s: &AppState, layout: HudLayout) -> El {
    let mut pill = row()
        .key("brand-pill")
        .px(12.0)
        .py(6.8)
        .gap(8.0)
        .center_y()
        .radius(999.0)
        .fill(glass_bg())
        .border(1.0, glass_border())
        .box_shadow(glass_shadow())
        .child(
            el().size(7.0, 7.0)
                .radius(3.5)
                .fill(ui_color(0xffcb52, 1.0)),
        )
        .child(
            text("RELIC × RUNE")
                .font(font_style(11.5, 700.0))
                .color(ui_color(0xffe69c, 1.0)),
        );
    if !layout.compact() {
        pill = pill.child(el().w(1.0).h(11.0).fill(hairline())).child(
            text(if s.quality.settings().msaa {
                "Zero-Copy 4× MSAA"
            } else {
                "Zero-Copy 3D"
            })
            .font(font_style(10.8, 450.0))
            .color(ui_color(0x98a1b2, 0.95)),
        );
    }
    pill
}

fn status_pill(s: &AppState, layout: HudLayout) -> El {
    let shattered = s.scene == SceneKind::Sculpture && s.relic.any_shattered();
    let dot = if s.show_perf_overlay {
        ui_color(0x34d399, 1.0)
    } else if shattered {
        ui_color(0xff9a28, 1.0)
    } else {
        ui_color(0xffcb52, 1.0)
    };
    let full = s.status_pill_label();
    let shown = if layout.compact() {
        format!("{:.0} FPS", s.frame_stats.smoothed_fps())
    } else {
        full.clone()
    };
    row()
        .key("perf-status-pill")
        .role("button")
        .label(format!("{full} (F3 performance overlay)"))
        .px(11.5)
        .py(6.8)
        .gap(7.0)
        .center_y()
        .radius(999.0)
        .fill(if s.show_perf_overlay {
            ui_color(0x161a24, 0.90)
        } else if shattered {
            ui_color(0x1f1608, 0.86)
        } else {
            glass_bg()
        })
        .border(
            1.0,
            if s.show_perf_overlay || shattered {
                ui_color(0xffcb52, 0.55)
            } else {
                glass_border()
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(|s: &mut AppState| s.show_perf_overlay = !s.show_perf_overlay)
        .child(el().size(6.5, 6.5).radius(3.25).fill(dot))
        .child(
            text(shown)
                .key("perf-status-text")
                .font(font_style(10.8, 580.0))
                .color(if s.show_perf_overlay {
                    ui_color(0xffe69c, 1.0)
                } else {
                    ui_color(0xf5f7fa, 1.0)
                }),
        )
}

/// A pill that opens or closes `panel`: the quality button of the wide top bar, and the chips
/// of the compact one (which share the width, `fill`).
fn panel_chip(s: &AppState, key: &str, label: String, panel: HudPanel, fill: bool) -> El {
    let active = s.panel == panel;
    let mut chip = row()
        .key(key)
        .role("button")
        .label(format!(
            "{label}: {}",
            if active { "open" } else { "closed" }
        ))
        .px(12.0)
        .py(if fill { 9.0 } else { 6.8 })
        .center()
        .radius(999.0)
        .fill(if active {
            ui_color(0x2a2110, 0.92)
        } else {
            glass_bg()
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.58)
            } else {
                glass_border()
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(move |s: &mut AppState| s.panel = s.panel.toggled(panel))
        .child(
            text(label)
                .font(font_style(if fill { 12.0 } else { 10.8 }, 600.0))
                .color(if active {
                    ui_color(0xffe69c, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }),
        );
    if fill {
        chip = chip.grow(1.0).w(0.0);
    }
    chip
}

fn scene_card(s: &AppState, layout: HudLayout) -> Option<El> {
    match s.scene {
        SceneKind::Materials => Some(build_materials_studio_card(s)),
        SceneKind::Tier1Lab => Some(build_tier1_lab_card(s)),
        SceneKind::Tier2Lab => Some(build_tier2_lab_card(s)),
        SceneKind::Tier3Studio => Some(build_tier3_studio_card(s)),
        SceneKind::Tier4Arena => Some(build_tier4_arena_card(s)),
        SceneKind::Feature(id) => Some(feature_panel::build_feature_card(s, id, layout)),
        SceneKind::Sculpture => None,
    }
}

fn dock_action(
    layout: HudLayout,
    key: &str,
    label: &str,
    shortcut: &str,
    active: bool,
    on_click: impl Fn(&mut AppState) + 'static,
) -> El {
    let compact = layout.compact();
    let ink = if active {
        ui_color(0xffe8a3, 1.0)
    } else {
        ui_color(0xedf0f5, 0.94)
    };
    let mut action = row()
        .key(key)
        .role("button")
        .label(format!("{label} ({shortcut})"))
        .px(if compact { 10.0 } else { 11.0 })
        .py(if compact { 9.5 } else { 6.0 })
        .gap(6.5)
        .center_y()
        .radius(999.0)
        .fill(if active {
            ui_color(0xffcb52, 0.18)
        } else {
            Color::TRANSPARENT
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.55)
            } else {
                Color::TRANSPARENT
            },
        )
        .hover_fill(if active {
            ui_color(0xffcb52, 0.26)
        } else {
            ui_color(0xffffff, 0.07)
        })
        .cursor(Cursor::Pointer)
        .on_press(on_click)
        .child(text(label).font(font_style(12.0, 540.0)).color(ink));
    // A keycap is a promise of a keyboard, which a phone does not have.
    if !compact {
        action = action.child(keycap_pill(shortcut, active));
    }
    action
}

fn build_dock(s: &AppState, layout: HudLayout) -> El {
    let compact = layout.compact();
    let mut dock = row()
        .key("bottom-glass-dock")
        .px(if compact { 5.0 } else { 7.0 })
        .py(if compact { 4.0 } else { 5.5 })
        .gap(if compact { 2.0 } else { 4.0 })
        .center_y()
        .radius(999.0)
        .fill(glass_bg())
        .border(1.0, glass_border())
        .box_shadow(glass_shadow());
    let divider = || el().w(1.0).h(16.0).mx(2.0).fill(hairline());

    match s.scene {
        SceneKind::Sculpture => {
            dock = dock
                .child(dock_action(
                    layout,
                    "btn-shatter",
                    "Shatter",
                    "X",
                    false,
                    |s: &mut AppState| s.trigger_shatter_all(),
                ))
                .child(dock_action(
                    layout,
                    "btn-rebuild",
                    "Rebuild",
                    "R",
                    s.relic.any_shattered(),
                    |s: &mut AppState| s.trigger_rebuild_or_wave(),
                ))
                .child(divider());
        }
        SceneKind::Tier2Lab => {
            dock = dock
                .child(dock_action(
                    layout,
                    "btn-rebuild",
                    "Crossfade",
                    "C",
                    false,
                    |s: &mut AppState| s.crossfade_tier2(),
                ))
                .child(divider());
        }
        SceneKind::Tier3Studio => {
            dock = dock
                .child(dock_action(
                    layout,
                    "btn-rebuild",
                    "Cycle HDR",
                    "I",
                    false,
                    |s: &mut AppState| {
                        let _ = s.tier3.cycle_env_preset();
                    },
                ))
                .child(divider());
        }
        SceneKind::Tier4Arena => {
            dock = dock
                .child(dock_action(
                    layout,
                    "btn-rebuild",
                    "Cannon",
                    "Space",
                    false,
                    |s: &mut AppState| s.fire_tier4_cannon(),
                ))
                .child(divider());
        }
        SceneKind::Feature(_) => {}
        SceneKind::Materials | SceneKind::Tier1Lab => {
            dock = dock
                .child(dock_action(
                    layout,
                    "btn-rebuild",
                    "Pulse Wave",
                    "R",
                    false,
                    |s: &mut AppState| s.trigger_rebuild_or_wave(),
                ))
                .child(divider());
        }
    }

    // On a phone the post-processing switch lives in the quality pane, which leaves the dock
    // narrow enough for the screen.
    if !compact {
        dock = dock.child(dock_action(
            layout,
            "btn-postfx",
            "PostFX",
            "V",
            s.postfx_enabled,
            |s: &mut AppState| s.toggle_postfx(),
        ));
    }
    let turntable_shortcut = if s.scene == SceneKind::Tier4Arena {
        "U"
    } else {
        "Space"
    };
    dock.child(dock_action(
        layout,
        "btn-turntable",
        if compact { "Spin" } else { "Turntable" },
        turntable_shortcut,
        s.auto_orbit,
        |s: &mut AppState| s.auto_orbit = !s.auto_orbit,
    ))
    .child(dock_action(
        layout,
        "btn-pan",
        if s.pan_mode { "Pan" } else { "Orbit" },
        "P",
        s.pan_mode,
        |s: &mut AppState| s.pan_mode = !s.pan_mode,
    ))
    .child(dock_action(
        layout,
        "btn-reset",
        "Reset",
        "0",
        false,
        |s: &mut AppState| s.reset_camera(),
    ))
}

/// Top-left Scene Switcher pill showing the active scene with a dropdown chevron and `Tab` keycap;
/// clicking or pressing `Tab` toggles the centered Categorized Scene Picker Overlay.
fn scene_switcher_pill(s: &AppState) -> El {
    let active = s.panel == HudPanel::Scenes;
    let scene_label = s.scene.label();
    let chevron = if active { "▴" } else { "▾" };
    row()
        .key("btn-scenes")
        .role("button")
        .label(format!(
            "Scene: {scene_label} (Tab): {}",
            if active { "open" } else { "closed" }
        ))
        .px(11.5)
        .py(5.5)
        .gap(6.5)
        .center_y()
        .radius(999.0)
        .fill(if active {
            ui_color(0x2a2110, 0.92)
        } else {
            glass_bg()
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.60)
            } else {
                glass_border()
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(|s: &mut AppState| s.panel = s.panel.toggled(HudPanel::Scenes))
        .child(
            text(format!("{scene_label} {chevron}"))
                .key("btn-scenes-label")
                .font(font_style(11.0, 620.0))
                .color(if active {
                    ui_color(0xffe69c, 1.0)
                } else {
                    ui_color(0xf0f3f8, 0.96)
                }),
        )
        .child(keycap_pill("Tab", active))
}

/// Dedicated top-bar Inspector toggle button so users can collapse the right-hand scene panel
/// for a completely unobstructed full-bleed 3D viewport.
fn inspector_button(s: &AppState) -> El {
    let active = s.inspector_open && s.panel != HudPanel::Settings;
    let keycap = if s.scene == SceneKind::Tier3Studio {
        "\\"
    } else {
        "I"
    };
    row()
        .key("btn-inspector")
        .role("button")
        .label(format!(
            "Scene Inspector ({keycap}): {}",
            if active { "open" } else { "closed" }
        ))
        .px(11.0)
        .py(5.5)
        .gap(6.0)
        .center_y()
        .radius(999.0)
        .fill(if active {
            ui_color(0x2a2110, 0.92)
        } else {
            glass_bg()
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.58)
            } else {
                glass_border()
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(|s: &mut AppState| {
            if s.panel == HudPanel::Settings {
                s.panel = HudPanel::Closed;
                s.inspector_open = true;
            } else {
                s.inspector_open = !s.inspector_open;
            }
        })
        .child(
            text("Inspector")
                .font(font_style(10.8, 600.0))
                .color(if active {
                    ui_color(0xffe69c, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }),
        )
        .child(keycap_pill(keycap, active))
}

/// Dedicated top-bar Settings button with `,` hotkey hint; opens or closes the Render Settings
/// overlay alongside the `Quality · ...` pill.
fn settings_button(s: &AppState) -> El {
    let active = s.panel == HudPanel::Settings;
    row()
        .key("btn-settings-open")
        .role("button")
        .label(format!(
            "Render Settings (,): {}",
            if active { "open" } else { "closed" }
        ))
        .px(11.0)
        .py(5.5)
        .gap(6.0)
        .center_y()
        .radius(999.0)
        .fill(if active {
            ui_color(0x2a2110, 0.92)
        } else {
            glass_bg()
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.58)
            } else {
                glass_border()
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(|s: &mut AppState| s.panel = s.panel.toggled(HudPanel::Settings))
        .child(
            text("Settings")
                .font(font_style(10.8, 600.0))
                .color(if active {
                    ui_color(0xffe69c, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }),
        )
        .child(keycap_pill(",", active))
}

/// Everything between the top bar and the dock of a wide window: the perf overlay and the
/// scene's card (or the render settings overlay in its place) down the right edge.
///
/// Every branch sets `.min_h(0.0)` so tall right-hand cards never push the bottom dock off-screen.
fn wide_middle(s: &AppState) -> El {
    if s.panel == HudPanel::Settings {
        let settings = settings_panel::build_settings_card(s, HudLayout::Wide);
        let mut right = row().h_full().min_h(0.0).gap(8.0);
        if s.show_perf_overlay {
            right = right.child(col().child(build_perf_overlay_card(s)));
        }
        right = right.child(settings);
        return row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .py(8.0)
            .child(el().grow(1.0))
            .child(right);
    }
    let card = if s.inspector_anim.is_visible(s.inspector_open) {
        scene_card(s, HudLayout::Wide).map(|card| {
            let t = s.inspector_anim.eased();
            if t < 0.999 {
                let alpha = if s.inspector_open { t.max(0.08) } else { t };
                col()
                    .max_h_full()
                    .min_h(0.0)
                    .pt((1.0 - alpha) * 12.0)
                    .opacity(alpha)
                    .child(card)
            } else {
                card
            }
        })
    } else {
        None
    };
    match (s.show_perf_overlay, card) {
        (false, None) => el().w_full().grow(1.0).min_h(0.0),
        (false, Some(card)) => row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .py(8.0)
            .center_y()
            .child(el().grow(1.0))
            .child(card),
        (true, None) => row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .py(8.0)
            .child(el().grow(1.0))
            .child(col().child(build_perf_overlay_card(s))),
        (true, Some(card)) => row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .py(8.0)
            .child(el().grow(1.0))
            .child(
                col()
                    .h_full()
                    .min_h(0.0)
                    .gap(6.0)
                    .child(build_perf_overlay_card(s))
                    .child(col().grow(1.0).min_h(0.0).center_y().child(card)),
            ),
    }
}

fn wide_hud(s: &AppState, insets: [f32; 4]) -> El {
    let layout = HudLayout::Wide;
    let [top, right, bottom, left] = insets;
    let mut right_bar = row()
        .grow(1.0)
        .gap(6.0)
        .center_y()
        .child(el().grow(1.0))
        .child(occlude_3d(status_pill(s, layout)));
    if s.scene != SceneKind::Sculpture {
        right_bar = right_bar.child(occlude_3d(inspector_button(s)));
    }
    right_bar = right_bar
        .child(occlude_3d(panel_chip(
            s,
            "btn-settings",
            format!("Quality · {}", s.quality.label()),
            HudPanel::Settings,
            false,
        )))
        .child(occlude_3d(settings_button(s)));
    let top_bar = row()
        .w_full()
        .center_y()
        .child(
            row()
                .grow(1.0)
                .gap(8.0)
                .center_y()
                .child(occlude_3d(brand_pill(s, layout)))
                .child(occlude_3d(scene_switcher_pill(s))),
        )
        .child(right_bar);
    let mut root = el().absolute(0.0, 0.0).w_full().h_full().child(
        col()
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .pl(22.0 + left)
            .pr(22.0 + right)
            .pt(18.0 + top)
            .pb(18.0 + bottom)
            .child(top_bar)
            .child(wide_middle(s))
            .child(
                row()
                    .w_full()
                    .center()
                    .child(occlude_3d(build_dock(s, layout))),
            ),
    );
    if s.scene_picker_anim.is_visible(s.panel == HudPanel::Scenes) {
        root = root.child(scene_menu::build_scene_picker_overlay(s, insets));
    }
    root
}

fn compact_hud(s: &AppState, insets: [f32; 4]) -> El {
    let layout = HudLayout::Compact;
    let [top, right, bottom, left] = insets;
    let card = scene_card(s, layout);
    let has_controls = card.is_some();
    let open = match s.panel {
        HudPanel::Scenes => Some(scene_menu::build_scene_menu(s, layout)),
        HudPanel::Settings => Some(settings_panel::build_settings_card(s, layout)),
        HudPanel::Controls => card,
        HudPanel::Closed => s.show_perf_overlay.then(|| build_perf_overlay_card(s)),
    };

    let mut chips = row().w_full().gap(6.0).child(occlude_3d(panel_chip(
        s,
        "chip-scenes",
        "Scenes".to_string(),
        HudPanel::Scenes,
        true,
    )));
    if has_controls {
        chips = chips.child(occlude_3d(panel_chip(
            s,
            "chip-controls",
            "Controls".to_string(),
            HudPanel::Controls,
            true,
        )));
    }
    chips = chips.child(occlude_3d(panel_chip(
        s,
        "btn-settings",
        "Settings".to_string(),
        HudPanel::Settings,
        true,
    )));

    // The open panel scrolls inside whatever height the bars leave it, so a tall card stays
    // reachable on a phone held sideways.
    let middle = match open {
        Some(panel) => col()
            .key("hud-panel-scroll")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .my(8.0)
            .scroll(rune::ScrollSpec::default())
            .child(row().w_full().center().child(panel)),
        None => el().w_full().grow(1.0),
    };

    col()
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .pl(10.0 + left)
        .pr(10.0 + right)
        .pt(10.0 + top)
        .pb(10.0 + bottom)
        .child(
            row()
                .w_full()
                .center_y()
                .child(occlude_3d(brand_pill(s, layout)))
                .child(el().grow(1.0))
                .child(occlude_3d(status_pill(s, layout))),
        )
        .child(el().h(6.0))
        .child(chips)
        .child(middle)
        .child(
            row()
                .w_full()
                .center()
                .child(occlude_3d(build_dock(s, layout))),
        )
}

/// The whole window: the 3D viewport under the HUD for the window's size.
pub fn view(s: &AppState, cx: &mut Cx<AppState>) -> El {
    let (width, height) = cx.window_size();
    let insets = cx.safe_area();
    let layout = HudLayout::for_window(width, height);
    let hud = match layout {
        HudLayout::Wide => wide_hud(s, insets),
        HudLayout::Compact => compact_hud(s, insets),
    };
    // A panel open on a phone (or the centered Scene Picker on desktop) covers the view, and pins
    // drawn under it would show through.
    let covered = s.panel == HudPanel::Scenes
        || (layout == HudLayout::Compact && s.panel != HudPanel::Closed);
    let anchor_layer = if s.scene == SceneKind::Tier3Studio && !covered {
        build_tier3_anchor_overlay(s)
    } else {
        el()
    };
    el().key("app-root")
        .w_full()
        .h_full()
        .fill(ui_color(s.scene.background_hex(), 1.0))
        .child(viewport_el(s))
        .child(anchor_layer)
        .child(hud)
}

/// Toggleable obsidian-glass performance overlay (`"perf-overlay-card"`) below `"perf-status-pill"`.
fn build_perf_overlay_card(s: &AppState) -> El {
    const SPARK_H: f32 = 20.0;
    const SPARK_CEIL_MS: f32 = 33.33;

    let snap = s.frame_stats.snapshot(s.render_stats);
    let rs = snap.render;
    let subtle_border = ui_color(0xffffff, 0.10);

    let bars: Vec<El> = s
        .frame_stats
        .recent_ms()
        .iter()
        .enumerate()
        .map(|(i, &ms)| {
            let norm = (ms / SPARK_CEIL_MS).clamp(0.0, 1.0);
            let bar_h = if ms <= 0.0 {
                2.0
            } else {
                (norm * SPARK_H).clamp(2.5, SPARK_H)
            };
            let color = if ms <= 0.0 {
                ui_color(0xffffff, 0.10)
            } else if ms <= 10.5 {
                ui_color(0x34d399, 0.92) // emerald (100-120+ FPS)
            } else if ms <= 18.0 {
                ui_color(0xffcb52, 0.92) // gold (~60 FPS)
            } else {
                ui_color(0xfb7185, 0.95) // coral (>18ms spike)
            };
            col()
                .key(format!("perf-spark-bar-{i}"))
                .w(3.4)
                .h(SPARK_H)
                .child(el().grow(1.0))
                .child(el().w(3.4).h(bar_h).radius(1.2).fill(color))
        })
        .collect();

    debug_assert_eq!(bars.len(), FRAME_HISTORY_LEN);

    occlude_3d(
        col()
            .key("perf-overlay-card")
            .w(292.0)
            .px(13.0)
            .py(7.5)
            .gap(4.0)
            .radius(14.0)
            .fill(ui_color(0x090b10, 0.88))
            .border(1.0, ui_color(0xffcb52, 0.36))
            .box_shadow(glass_shadow())
            .child(
                row()
                    .w_full()
                    .center_y()
                    .gap(6.0)
                    .child(
                        text(format!("{:.0} FPS", snap.smoothed_fps))
                            .key("perf-fps-value")
                            .font(font_style(12.5, 720.0))
                            .color(ui_color(0xffe69c, 1.0)),
                    )
                    .child(
                        text(format!(
                            "avg {:.2} ms · max {:.2} ms",
                            snap.avg_ms, snap.max_ms
                        ))
                        .key("perf-ms-summary")
                        .font(font_style(9.8, 500.0))
                        .color(ui_color(0xb0b8c6, 0.94))
                        .grow(1.0),
                    )
                    .child(keycap_pill("F3", true)),
            )
            .child(
                row()
                    .key("perf-sparkline")
                    .w_full()
                    .h(SPARK_H + 6.0)
                    .px(5.0)
                    .py(3.0)
                    .gap(1.0)
                    .radius(6.0)
                    .fill(ui_color(0xffffff, 0.04))
                    .border(1.0, subtle_border)
                    .children(bars),
            )
            .child(el().w_full().h(1.0).fill(subtle_border))
            .child(
                col()
                    .w_full()
                    .gap(1.2)
                    .child(perf_stat_row(
                        "perf-draws",
                        "Draws",
                        rs.draw_calls.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-instances",
                        "Instances",
                        rs.instances.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-culled",
                        "Culled Meshes",
                        rs.culled_meshes.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-lods",
                        "Active LODs",
                        rs.active_lods.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-triangles",
                        "Triangles",
                        format_compact_u64(rs.triangles),
                    ))
                    .child(perf_stat_row(
                        "perf-lights",
                        "Lights",
                        rs.active_lights.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-shadows",
                        "Shadow Tiles",
                        rs.shadow_tiles.to_string(),
                    ))
                    .child(perf_stat_row(
                        "perf-prims",
                        "Particles / Sprites / Lines",
                        format!(
                            "{} / {} / {}",
                            format_particle_count(rs.particles as usize),
                            rs.sprites,
                            rs.lines
                        ),
                    ))
                    .child(perf_stat_row(
                        "perf-caches",
                        "Cached Batches / Textures",
                        format!("{} / {}", rs.cached_batches, rs.cached_textures),
                    ))
                    .children(gpu_pass_rows(s)),
            ),
    )
}

pub(crate) fn perf_stat_row(key: &str, label: &str, value: String) -> El {
    row()
        .w_full()
        .center_y()
        .child(
            text(label)
                .font(font_style(10.0, 480.0))
                .color(ui_color(0x98a1b2, 0.94))
                .grow(1.0),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(10.5, 620.0))
                .color(ui_color(0xf5f7fa, 1.0)),
        )
}

/// Rows of the performance overlay giving each pass's GPU time, while the device has timestamp
/// queries (`GpuTimings`); none otherwise.
pub(crate) fn gpu_pass_rows(s: &AppState) -> Vec<El> {
    let Some(timings) = &s.gpu_timings else {
        return Vec::new();
    };
    let total = format!("{:.2} ms", timings.total_ms());
    let mut rows = vec![perf_stat_row("perf-gpu-total", "GPU passes", total)];
    rows.extend(timings.passes().iter().map(|(name, ms)| {
        let key = format!("perf-gpu-{}", name.replace(' ', "-"));
        perf_stat_row(&key, &format!("  {name}"), format!("{ms:.2} ms"))
    }));
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::{QualityMode, QualityPreset};
    use rune::{Env, Runtime};

    const PHONE: (f32, f32) = (390.0, 844.0);

    fn runtime(size: (f32, f32)) -> Runtime<AppState> {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, size, env);
        rt.frame(0.0);
        rt
    }

    fn click(rt: &mut Runtime<AppState>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("missing UI element {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    /// Switches scene from outside the UI and lays the window out again.
    fn show(rt: &mut Runtime<AppState>, scene: SceneKind) {
        rt.state.set_scene(scene);
        rt.invalidate();
        rt.frame(1.0 / 60.0);
    }

    #[test]
    fn layout_is_compact_for_phones_either_way_up_and_wide_for_desktops() {
        assert_eq!(HudLayout::for_window(1408.0, 768.0), HudLayout::Wide);
        assert_eq!(HudLayout::for_window(1024.0, 768.0), HudLayout::Wide);
        assert_eq!(HudLayout::for_window(390.0, 844.0), HudLayout::Compact);
        assert_eq!(HudLayout::for_window(844.0, 390.0), HudLayout::Compact);
        assert_eq!(HudLayout::for_window(768.0, 1024.0), HudLayout::Compact);
    }

    #[test]
    fn a_phone_keeps_the_view_clear_until_a_chip_opens_one_panel() {
        let mut rt = runtime(PHONE);
        show(&mut rt, SceneKind::Materials);
        for hidden in ["scene-menu", "materials-floating-card", "settings-card"] {
            assert!(
                rt.find(hidden).is_none(),
                "{hidden} starts closed on a phone"
            );
        }
        assert!(
            rt.find("btn-postfx").is_none(),
            "the dock leaves PostFX to the pane"
        );

        click(&mut rt, "chip-controls");
        assert!(rt.find("materials-floating-card").is_some());
        click(&mut rt, "btn-settings");
        assert!(rt.find("settings-card").is_some());
        assert!(
            rt.find("materials-floating-card").is_none(),
            "opening one panel closes the other"
        );
        click(&mut rt, "btn-settings");
        assert_eq!(rt.state.panel, HudPanel::Closed);

        click(&mut rt, "chip-scenes");
        click(&mut rt, &scene_menu::menu_key(SceneKind::Tier3Studio));
        assert_eq!(rt.state.scene, SceneKind::Tier3Studio);
        assert_eq!(
            rt.state.panel,
            HudPanel::Closed,
            "picking a scene closes the menu that covered it"
        );
    }

    #[test]
    fn every_phone_panel_and_the_dock_fit_the_screen_width() {
        for scene in SceneKind::all() {
            for panel in [
                HudPanel::Closed,
                HudPanel::Scenes,
                HudPanel::Controls,
                HudPanel::Settings,
            ] {
                let mut rt = runtime((360.0, 740.0));
                rt.state.panel = panel;
                show(&mut rt, scene);
                let (dock, _) = rt
                    .presented("bottom-glass-dock")
                    .expect("the dock is always up");
                let mut shown = vec![("bottom-glass-dock", dock)];
                for key in ["scene-menu", "settings-card", "hud-panel-scroll"] {
                    shown.extend(rt.presented(key).map(|(rect, _)| (key, rect)));
                }
                assert_eq!(
                    shown.len() > 1,
                    panel != HudPanel::Closed
                        && (panel != HudPanel::Controls || scene != SceneKind::Sculpture),
                    "{panel:?} in {scene:?}"
                );
                for (key, [x, _, w, _]) in shown {
                    assert!(
                        x >= 0.0 && x + w <= 360.0,
                        "{key} spans {x}..{} in {scene:?} with {panel:?}",
                        x + w
                    );
                }
            }
        }
    }

    #[test]
    fn a_wide_window_shows_the_pane_in_place_of_the_scene_card() {
        let mut rt = runtime((1408.0, 768.0));
        show(&mut rt, SceneKind::Materials);
        assert!(
            rt.find("scene-menu").is_none(),
            "desktop starts with the scene picker closed to free the left viewport"
        );
        assert!(rt.find("btn-scenes").is_some());
        assert!(rt.find("materials-floating-card").is_some());
        click(&mut rt, "btn-settings");
        assert!(rt.find("settings-card").is_some());
        assert!(rt.find("materials-floating-card").is_none());
        click(&mut rt, "btn-settings");
        assert!(rt.find("materials-floating-card").is_some());
    }

    #[test]
    fn scene_picker_overlay_toggles_filters_scrolls_and_animates_to_rest() {
        let mut rt = runtime((1408.0, 768.0));
        rt.on_key = Some(on_key);
        assert!(rt.find("scene-menu").is_none());

        // Clicking the top-left pill opens the Categorized Scene Picker Overlay.
        click(&mut rt, "btn-scenes");
        assert_eq!(rt.state.panel, HudPanel::Scenes);
        assert!(rt.find("scene-menu").is_some());
        assert!(
            rt.state
                .scene_picker_anim
                .is_animating(rt.state.panel == HudPanel::Scenes),
            "opening starts a smooth transition"
        );
        for _ in 0..20 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(
            !rt.state
                .scene_picker_anim
                .is_animating(rt.state.panel == HudPanel::Scenes),
            "scene picker transition settles strictly to rest"
        );

        // Category filter pills filter to the selected category and back to All.
        click(&mut rt, "scene-filter-lighting");
        assert!(rt.find("tab-area-lights").is_some());
        assert!(rt.find("tab-sky-clouds").is_some());
        assert!(
            rt.find("tab-sculpture").is_none(),
            "Showcase scenes are hidden when Lighting filter is active"
        );
        click(&mut rt, "scene-filter-all");
        assert!(rt.find("tab-sculpture").is_some());

        // Wheel scrolling inside the modal scrolls content without zooming the 3D camera.
        let ([sx, sy, sw, sh], _) = rt
            .presented("scene-picker-scroll")
            .expect("scene-picker-scroll presented");
        let ([_, last_y_before, _, _], _) = rt
            .presented("tab-stereo-xr")
            .expect("last scene card presented");
        let cam_before = rt.state.rig.distance.target;
        rt.wheel_event(rune::WheelEvent::new(0.0, -320.0).at(sx + sw * 0.5, sy + sh * 0.5));
        rt.frame(1.0 / 60.0);
        let ([_, last_y_after, _, _], _) = rt
            .presented("tab-stereo-xr")
            .expect("last scene card still presented");
        assert!(
            (rt.state.rig.distance.target - cam_before).abs() < 1e-4,
            "scrolling the scene picker must not zoom the 3D camera"
        );
        assert!(
            last_y_after < last_y_before - 10.0,
            "wheel scroll must move bottom scene cards upward ({last_y_before} -> {last_y_after})"
        );

        // Clicking backdrop closes the overlay and animates smoothly to rest.
        rt.pointer_down(12.0, 400.0);
        rt.pointer_up(12.0, 400.0);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.panel, HudPanel::Closed);
        for _ in 0..20 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(rt.find("scene-menu").is_none());
        assert!(!rt.state.scene_picker_anim.is_animating(false));

        // Tab opens and Esc closes.
        rt.key(KeyEvent {
            key: Key::Tab,
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.panel, HudPanel::Scenes);
        rt.key(KeyEvent {
            key: Key::Escape,
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.panel, HudPanel::Closed);

        // Selecting a scene from the picker switches to it and closes the overlay.
        click(&mut rt, "btn-scenes");
        click(&mut rt, "scene-filter-lighting");
        click(&mut rt, "tab-sky-clouds");
        assert_eq!(
            rt.state.scene,
            SceneKind::parse("sky-clouds").expect("sky-clouds")
        );
        assert_eq!(rt.state.panel, HudPanel::Closed);
    }

    #[test]
    fn inspector_button_and_hotkey_collapse_right_card_and_settle_to_rest() {
        let mut rt = runtime((1408.0, 768.0));
        rt.on_key = Some(on_key);
        show(&mut rt, SceneKind::Materials);
        assert!(rt.find("btn-inspector").is_some());
        assert!(rt.find("materials-floating-card").is_some());

        // Collapse via button and settle animation.
        click(&mut rt, "btn-inspector");
        assert!(!rt.state.inspector_open);
        assert!(rt.state.inspector_anim.is_animating(false));
        for _ in 0..20 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.inspector_anim.is_animating(false));
        assert!(
            rt.find("materials-floating-card").is_none(),
            "collapsed inspector hides the right-hand card completely"
        );

        // Re-open via `I` hotkey and settle animation.
        rt.key(KeyEvent {
            key: Key::Text("i".into()),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.state.inspector_open);
        for _ in 0..20 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.inspector_anim.is_animating(true));
        assert!(rt.find("materials-floating-card").is_some());
    }

    #[test]
    fn every_scene_inspector_fits_between_top_bar_and_dock_without_overflow() {
        let mut rt = runtime((1408.0, 768.0));
        for perf_on in [false, true] {
            rt.state.show_perf_overlay = perf_on;
            for scene in SceneKind::all() {
                show(&mut rt, scene);
                let (brand, _) = rt.presented("brand-pill").expect("brand-pill");
                let (scenes_btn, _) = rt.presented("btn-scenes").expect("btn-scenes");
                let (status, _) = rt.presented("perf-status-pill").expect("perf-status-pill");
                let (dock, _) = rt
                    .presented("bottom-glass-dock")
                    .expect("bottom-glass-dock");

                // Top bar pills must never overlap or overflow 1408px.
                assert!(
                    brand[0] + brand[2] <= scenes_btn[0]
                        && scenes_btn[0] + scenes_btn[2] <= status[0]
                        && status[0] + status[2] <= 1408.0,
                    "{scene:?} (perf={perf_on}): top bar overlap brand={brand:?} scenes={scenes_btn:?} status={status:?}"
                );
                // Bottom dock must NEVER be pushed off-screen on 768p!
                assert!(
                    dock[1] >= 0.0 && dock[1] + dock[3] <= 768.0,
                    "{scene:?} (perf={perf_on}): bottom-glass-dock clipped outside 768px viewport: {dock:?}"
                );

                let card_key = match scene {
                    SceneKind::Sculpture => None,
                    SceneKind::Materials => Some("materials-floating-card"),
                    SceneKind::Tier1Lab => Some("lab-inspector-card"),
                    SceneKind::Tier2Lab => Some("tier2-studio-card"),
                    SceneKind::Tier3Studio => Some("tier3-studio-card"),
                    SceneKind::Tier4Arena => Some("tier4-arena-card"),
                    SceneKind::Feature(_) => Some("feature-card"),
                };
                if let Some(ck) = card_key {
                    let (card, _) = rt
                        .presented(ck)
                        .unwrap_or_else(|| panic!("{scene:?} missing {ck}"));
                    assert!(
                        card[0] >= 0.0 && card[0] + card[2] <= 1408.0,
                        "{scene:?} (perf={perf_on}): {ck} overflowed horizontally: {card:?}"
                    );
                    assert!(
                        card[1] >= brand[1] + brand[3] - 0.5 && card[1] + card[3] <= dock[1] + 0.5,
                        "{scene:?} (perf={perf_on}): {ck} overlapped top bar or dock: top={} card={card:?} dock={dock:?}",
                        brand[1] + brand[3]
                    );
                    if let SceneKind::Feature(id) = scene {
                        for key in ["feature-title", "feature-summary"] {
                            let (r, _) = rt
                                .presented(key)
                                .unwrap_or_else(|| panic!("{scene:?} missing {key}"));
                            assert!(
                                r[0] >= card[0] - 0.5 && r[0] + r[2] <= card[0] + card[2] + 1.0,
                                "{scene:?}: {key} overflowed feature-card: {r:?} vs {card:?}"
                            );
                        }
                        let mut readout_rects: Vec<(String, [f32; 4])> = Vec::new();
                        for readout in rt.state.features.get(id).readouts() {
                            let key =
                                format!("feature-readout-{}", readout.label.to_ascii_lowercase());
                            let (r, _) = rt
                                .presented(&key)
                                .unwrap_or_else(|| panic!("{scene:?} missing {key}"));
                            assert!(
                                r[0] >= card[0] - 0.5 && r[0] + r[2] <= card[0] + card[2] + 1.0,
                                "{scene:?}: readout {key} overflowed feature-card: {r:?} vs {card:?}"
                            );
                            for (other_key, o) in &readout_rects {
                                let overlap_x = r[0] < o[0] + o[2] && o[0] < r[0] + r[2];
                                let overlap_y = r[1] < o[1] + o[3] && o[1] < r[1] + r[3];
                                assert!(
                                    !(overlap_x && overlap_y),
                                    "{scene:?}: readouts {key} ({r:?}) and {other_key} ({o:?}) overlapped"
                                );
                            }
                            readout_rects.push((key, r));
                        }
                        for control in rt.state.features.get(id).controls() {
                            let key = feature_panel::control_key(id, control.id);
                            if let Some((r, _)) = rt.presented(&key) {
                                assert!(
                                    r[0] >= card[0] - 0.5 && r[0] + r[2] <= card[0] + card[2] + 1.0,
                                    "{scene:?}: control {key} overflowed feature-card: {r:?} vs {card:?}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Tall-control scene (`audio-pulse`) scrolls its right-hand card without zooming 3D.
        rt.state.show_perf_overlay = false;
        let audio = SceneKind::parse("audio-pulse").expect("audio-pulse");
        show(&mut rt, audio);
        let ([cx, cy, cw, ch], _) = rt.presented("feature-card").expect("feature-card");
        let audio_id = match audio {
            SceneKind::Feature(id) => id,
            _ => unreachable!(),
        };
        let last_ctrl = rt
            .state
            .features
            .get(audio_id)
            .controls()
            .last()
            .expect("audio-pulse has controls")
            .id;
        let last_key = feature_panel::control_key(audio_id, last_ctrl);
        if let Some(([_, before_y, _, _], _)) = rt.presented(&last_key)
            && before_y > cy + ch
        {
            let cam_before = rt.state.rig.distance.target;
            rt.wheel_event(rune::WheelEvent::new(0.0, -240.0).at(cx + cw * 0.5, cy + ch * 0.5));
            rt.frame(1.0 / 60.0);
            let ([_, after_y, _, _], _) = rt.presented(&last_key).expect("last control");
            assert!(
                (rt.state.rig.distance.target - cam_before).abs() < 1e-4,
                "scrolling feature-card must not zoom 3D camera"
            );
            assert!(
                after_y < before_y - 10.0,
                "wheel scroll must move tall feature controls upward ({before_y} -> {after_y})"
            );
        }
    }

    #[test]
    fn grain_moves_with_the_scene_and_rests_with_it() {
        let mut rt = runtime((1408.0, 768.0));
        let s = &mut rt.state;
        // The sculpture comes to rest; the lab and studio scenes animate without end.
        s.set_scene(SceneKind::Sculpture);
        s.quality.look.grain = true;
        let seed = |s: &AppState| s.active_postfx().expect("postfx on").film_grain.seed;

        s.auto_orbit = true;
        let start = seed(s);
        for _ in 0..30 {
            s.step(1.0 / 60.0);
        }
        assert_ne!(seed(s), start, "the turntable carries the grain along");

        s.auto_orbit = false;
        for _ in 0..1200 {
            if !s.is_moving() {
                break;
            }
            s.step(1.0 / 60.0);
        }
        assert!(!s.is_moving(), "grain alone never keeps the scene moving");
        let rest = seed(s);
        for _ in 0..30 {
            s.step(1.0 / 60.0);
        }
        assert_eq!(seed(s), rest, "a scene at rest shows one grain pattern");
    }

    #[test]
    fn the_pane_switches_presets_settings_and_the_particle_budget() {
        let mut rt = runtime((1408.0, 1280.0));
        click(&mut rt, "btn-settings");
        assert_eq!(rt.state.quality.label(), "High");
        assert!(
            rt.state
                .active_postfx()
                .is_some_and(|c| c.bloom.enabled && c.ssao.enabled)
        );

        click(&mut rt, "quality-low");
        let low = QualityPreset::Low.settings();
        assert_eq!(*rt.state.quality.settings(), low);
        assert_eq!(rt.state.tier4.compute_particle_count(), low.particle_cap);
        let columns = |rt: &Runtime<AppState>| {
            let id = relic_example_scenes::FeatureId::parse("instancing").expect("the scene");
            rt.state.features.get(id).scene().instanced_meshes()[0]
                .mesh
                .instance_count()
        };
        assert_eq!(columns(&rt), 5_000, "Low draws a smaller island");
        assert!(
            rt.state
                .active_postfx()
                .is_some_and(|c| !c.bloom.enabled && !c.ssao.enabled && c.fxaa && c.hdr_compact),
            "Low keeps tone mapping, FXAA, and compact HDR, drops bloom and SSAO"
        );

        // Grain and vignette are a look, not a cost: switching them keeps the preset, and a
        // preset change keeps them.
        let look = |rt: &Runtime<AppState>| {
            let cfg = rt.state.active_postfx().expect("post-processing is on");
            (cfg.film_grain.enabled, cfg.vignette.enabled)
        };
        assert_eq!(look(&rt), (false, false), "both start off");
        click(&mut rt, "quality-film-grain");
        click(&mut rt, "quality-vignette");
        assert_eq!(look(&rt), (true, true));
        assert_eq!(rt.state.quality.label(), "Low");
        click(&mut rt, "quality-medium");
        assert_eq!(look(&rt), (true, true));
        click(&mut rt, "quality-vignette");
        assert_eq!(look(&rt), (true, false));
        click(&mut rt, "quality-low");

        click(&mut rt, "quality-bloom");
        assert_eq!(rt.state.quality.label(), "Custom");
        assert!(rt.state.active_postfx().is_some_and(|c| c.bloom.enabled));
        click(&mut rt, "quality-scale-75");
        assert!((rt.state.quality.settings().render_scale - 0.75).abs() < 1e-6);
        click(&mut rt, "quality-postfx");
        assert!(rt.state.active_postfx().is_none());

        click(&mut rt, "quality-auto");
        assert_eq!(rt.state.quality.mode(), QualityMode::Auto);
        click(&mut rt, "quality-ultra");
        assert!(rt.state.active_postfx().is_some_and(|c| {
            c.taa.enabled && c.ssao.vbgi && c.ssr.enabled && c.contact_shadows.enabled
        }));
        click(&mut rt, "quality-high");
        assert_eq!(
            rt.state.tier4.compute_particle_count(),
            QualityPreset::High.settings().particle_cap
        );
        assert_eq!(columns(&rt), 50_000);
    }

    #[test]
    fn the_aa_color_postfx_and_reset_controls_apply_across_scenes() {
        let mut rt = runtime((1408.0, 1280.0));
        rt.on_key = Some(on_key);
        // `,` opens Render Settings and `Esc` closes it.
        rt.key(KeyEvent {
            key: Key::Text(",".into()),
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.panel, HudPanel::Settings);
        rt.key(KeyEvent {
            key: Key::Escape,
            mods: rune::Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.panel, HudPanel::Closed);

        // Dedicated top-bar Settings button opens it too.
        click(&mut rt, "btn-settings-open");
        assert_eq!(rt.state.panel, HudPanel::Settings);

        // AA selector: Off / FXAA / SMAA / TAA (+ upscaling).
        click(&mut rt, "quality-aa-smaa");
        assert!(
            rt.state
                .active_postfx()
                .is_some_and(|c| c.smaa.enabled && !c.fxaa && !c.taa.enabled)
        );
        click(&mut rt, "quality-aa-taa");
        assert!(
            rt.state
                .active_postfx()
                .is_some_and(|c| c.taa.enabled && !c.taa.upscales() && !c.fxaa && !c.smaa.enabled)
        );
        click(&mut rt, "quality-upscaling");
        assert!(
            rt.state
                .active_postfx()
                .is_some_and(|c| c.taa.enabled && c.taa.upscales())
        );
        click(&mut rt, "quality-aa-off");
        assert!(
            rt.state
                .active_postfx()
                .is_some_and(|c| !c.fxaa && !c.smaa.enabled && !c.taa.enabled)
        );

        // Tone mapper, SGSR+RCAS, SSAO resolution, VBGI, SSR, Contact Shadows, Compact HDR persist across scenes.
        click(&mut rt, "quality-sgsr");
        assert!(rt.state.active_postfx().is_some_and(|c| c.upscale.filter
            == UpscaleFilter::SpatialEdge
            && c.upscale.sharpens()));
        click(&mut rt, "settings-tm-agx");
        click(&mut rt, "quality-ssao-half");
        click(&mut rt, "quality-vbgi");
        click(&mut rt, "quality-ssr");
        click(&mut rt, "quality-contact-shadows");
        click(&mut rt, "quality-hdr-compact");
        show(&mut rt, SceneKind::Materials);
        let cfg = rt.state.active_postfx().expect("postfx on");
        assert_eq!(cfg.tone_mapping, ToneMapping::AgX);
        assert_eq!(cfg.upscale.filter, UpscaleFilter::SpatialEdge);
        assert!(cfg.ssao.enabled && cfg.ssao.half_res && cfg.ssao.vbgi);
        assert!(cfg.ssr.enabled && cfg.contact_shadows.enabled && cfg.hdr_compact);

        // Reset Defaults restores everything cleanly.
        click(&mut rt, "btn-settings-reset");
        let reset = rt.state.active_postfx().expect("postfx on");
        assert_eq!(reset.tone_mapping, ToneMapping::Aces);
        assert_eq!(reset.upscale.filter, UpscaleFilter::None);
        assert!(!reset.ssao.vbgi && !reset.ssr.enabled && !reset.contact_shadows.enabled);
        assert!(!reset.hdr_compact);
    }

    #[test]
    fn settings_overlay_fits_between_top_bar_and_dock_on_768p() {
        let mut rt = runtime((1408.0, 768.0));
        click(&mut rt, "btn-settings-open");
        let ([_, y, _, h], _) = rt
            .presented("settings-card")
            .expect("settings card is visible");
        let ([_, dock_y, _, _], _) = rt.presented("bottom-glass-dock").expect("dock is visible");
        assert!(
            y >= 40.0 && y + h <= dock_y + 1.0,
            "settings card ({y}..{}) must sit cleanly above dock ({dock_y})",
            y + h
        );
        let ([sx, sy, sw, sh], _) = rt
            .presented("settings-scroll")
            .expect("settings scroll region is visible");
        let ([_, reset_y_before, _, _], _) = rt
            .presented("btn-settings-reset")
            .expect("reset button is present");
        let cam_before = rt.state.rig.distance.target;
        // Overscroll at the top must not zoom the 3D camera.
        rt.wheel_event(rune::WheelEvent::new(0.0, 240.0).at(sx + sw * 0.5, sy + sh * 0.5));
        rt.frame(1.0 / 60.0);
        let cam_overscroll = rt.state.rig.distance.target;
        assert!(
            (cam_overscroll - cam_before).abs() < 1e-4,
            "overscrolling settings must not zoom camera ({cam_before} -> {cam_overscroll})"
        );
        // Scrolling down must move the bottom controls upward into view without zooming 3D.
        rt.wheel_event(rune::WheelEvent::new(0.0, -240.0).at(sx + sw * 0.5, sy + sh * 0.5));
        rt.frame(1.0 / 60.0);
        let ([_, reset_y_after, _, _], _) = rt
            .presented("btn-settings-reset")
            .expect("reset button is still present");
        let cam_after = rt.state.rig.distance.target;
        assert!(
            (cam_after - cam_before).abs() < 1e-4,
            "scrolling settings must not zoom camera ({cam_before} -> {cam_after})"
        );
        assert!(
            reset_y_after < reset_y_before - 10.0,
            "wheel scroll must move settings content upward (reset y: before={reset_y_before}, after={reset_y_after}, scroll box: {sy}..{})",
            sy + sh
        );
    }

    #[test]
    fn a_tall_window_widens_the_lens_and_keeps_the_scene_out_of_its_fog() {
        let fov = |c: &Camera| match c.projection {
            Projection::Perspective { fov_y_rad, .. } => fov_y_rad,
            Projection::AsymmetricPerspective { fov, .. } => fov.vertical_fov_rad(),
            Projection::Orthographic { .. } => panic!("the orbit camera is a perspective one"),
        };
        let distance = |c: &Camera| (c.eye - c.target).length();
        // Half the width the camera sees at its target, which is what has to hold the scene.
        let half_width = |c: &Camera, aspect: f32| (fov(c) * 0.5).tan() * aspect * distance(c);
        let tall = PHONE.0 / PHONE.1;

        for scene in [
            SceneKind::Sculpture,
            SceneKind::Materials,
            SceneKind::Tier1Lab,
        ] {
            let mut s = AppState::default();
            s.set_scene(scene);
            s.resize_viewport(PHONE.0, PHONE.1);
            for _ in 0..600 {
                s.rig.step(1.0 / 60.0);
            }
            let plain = s.rig.camera(tall);
            let fitted = s.camera(tall);
            assert!(fov(&fitted) > fov(&plain), "{scene:?} gets a wider lens");
            assert!(
                distance(&fitted) <= distance(&plain) * 1.151,
                "{scene:?} stays close: backing away would fade it into its distance fog"
            );
            assert!(
                half_width(&fitted, tall) > half_width(&plain, tall) * 2.0,
                "{scene:?} shows much more of its width than the same camera unfitted"
            );
            let full_bleed = scene.home_camera_with_hud(false).focus;
            assert!(
                (fitted.target - full_bleed).length() < 1e-2,
                "{scene:?} is framed for the whole window: there are no side panels"
            );
        }

        let wide = AppState::default().camera(1408.0 / 768.0);
        let same = feature_host::portrait_fit(wide, 1408.0 / 768.0, 1.65);
        assert_eq!(
            (same.eye, fov(&same)),
            (wide.eye, fov(&wide)),
            "a wide window is left alone"
        );
    }

    #[test]
    fn a_pinch_on_the_view_zooms_like_the_wheel() {
        let mut rt = runtime(PHONE);
        let before = rt.state.rig.distance.target;
        rt.magnify_event(rune::MagnifyEvent::new(0.5).at(PHONE.0 * 0.5, PHONE.1 * 0.5));
        rt.frame(1.0 / 60.0);
        let after = rt.state.rig.distance.target;
        assert!(
            after < before * 0.8,
            "spreading two fingers moves the camera in ({before} -> {after})"
        );
    }
}
