//! Live toggleable Scene Outliner & Node Transform Inspector drawer (`F4` / `"btn-outliner"` /
//! `"scene-inspector-card"`).
//!
//! Pairs Wave 32B's right-hand `F3` Flamegraph Profiler with a left-hand live Scene Outliner &
//! Inspector drawer showing live scene counts (nodes, meshes, lights, textures), active camera
//! world position & field of view, a clickable scene-graph node outliner, and decomposed world
//! transform (`position`, `rotation` in degrees, `scale`) of the selected or hovered 3D node.
//!
//! Starts strictly [`SceneInspectorPhase::Closed`] so default viewport layouts and existing HUD
//! tests remain untouched, and settles to `is_animating() == false` once opened or closed so idle
//! GPU usage returns to `0%`.

use relic::core::glam::EulerRot;
use relic_example_scenes::SceneKind;
use relic_rune::prelude::*;

use super::hud::{HudLayout, occlude_3d_scrollable};
use super::{AppState, font_style, glass_shadow, keycap_pill, occlude_3d, ui_color};

/// Duration (seconds) of the drawer open/close transition.
const DRAWER_ANIM_DURATION: f32 = 0.18;

/// Desktop left-hand drawer width in logical points.
const DRAWER_W: f32 = 276.0;

/// Maximum rows displayed in the clickable scene-graph outliner list so 500-node scenes stay lean.
const MAX_OUTLINER_ROWS: usize = 18;

/// Explicit open/transition/closed state machine for the Live Scene Inspector drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum SceneInspectorPhase {
    /// Drawer is hidden and unmounted from the UI tree.
    #[default]
    Closed,
    /// Drawer is animating open (`progress ∈ (0.0..1.0)`), carrying optional pinned node selection.
    Opening {
        progress: f32,
        selected: Option<NodeId>,
    },
    /// Drawer is settled open (`animating == false`), carrying optional pinned node selection.
    Open { selected: Option<NodeId> },
    /// Drawer is animating closed (`progress ∈ (0.0..1.0)`).
    Closing {
        progress: f32,
        selected: Option<NodeId>,
    },
}

/// Per-app Live Scene Inspector drawer state owned by [`crate::AppState`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SceneInspectorState {
    phase: SceneInspectorPhase,
}

impl SceneInspectorState {
    /// Creates a default closed Scene Inspector state.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            phase: SceneInspectorPhase::Closed,
        }
    }

    /// Current phase of the state machine.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn phase(&self) -> SceneInspectorPhase {
        self.phase
    }

    /// Whether the drawer's target state is open ([`SceneInspectorPhase::Opening`] or
    /// [`SceneInspectorPhase::Open`]).
    #[inline]
    pub(crate) const fn is_open(&self) -> bool {
        matches!(
            self.phase,
            SceneInspectorPhase::Opening { .. } | SceneInspectorPhase::Open { .. }
        )
    }

    /// Whether the drawer should currently be mounted in the UI tree.
    #[inline]
    pub(crate) const fn is_visible(&self) -> bool {
        !matches!(self.phase, SceneInspectorPhase::Closed)
    }

    /// Whether an open/close transition is actively in flight.
    #[inline]
    pub(crate) const fn is_animating(&self) -> bool {
        matches!(
            self.phase,
            SceneInspectorPhase::Opening { .. } | SceneInspectorPhase::Closing { .. }
        )
    }

    /// Currently pinned outliner [`NodeId`], if any.
    #[inline]
    pub(crate) const fn selected_node(&self) -> Option<NodeId> {
        match self.phase {
            SceneInspectorPhase::Closed => None,
            SceneInspectorPhase::Opening { selected, .. }
            | SceneInspectorPhase::Open { selected }
            | SceneInspectorPhase::Closing { selected, .. } => selected,
        }
    }

    /// Smoothstep-eased opacity in `0.0..=1.0`.
    pub(crate) fn eased_opacity(&self) -> f32 {
        let p = match self.phase {
            SceneInspectorPhase::Closed => 0.0,
            SceneInspectorPhase::Open { .. } => 1.0,
            SceneInspectorPhase::Opening { progress, .. }
            | SceneInspectorPhase::Closing { progress, .. } => progress.clamp(0.0, 1.0),
        };
        p * p * (3.0 - 2.0 * p)
    }

    /// Toggles the drawer open or closed, reversing smoothly if clicked mid-transition.
    pub(crate) fn toggle(&mut self) {
        self.phase = match self.phase {
            SceneInspectorPhase::Closed => SceneInspectorPhase::Opening {
                progress: 0.0,
                selected: None,
            },
            SceneInspectorPhase::Closing { progress, selected } => {
                SceneInspectorPhase::Opening { progress, selected }
            }
            SceneInspectorPhase::Open { selected } => SceneInspectorPhase::Closing {
                progress: 1.0,
                selected,
            },
            SceneInspectorPhase::Opening { progress, selected } => {
                SceneInspectorPhase::Closing { progress, selected }
            }
        };
    }

    /// Snaps immediately to `open` without animation.
    #[cfg(test)]
    pub(crate) fn snap(&mut self, open: bool) {
        let selected = self.selected_node();
        self.phase = if open {
            SceneInspectorPhase::Open { selected }
        } else {
            SceneInspectorPhase::Closed
        };
    }

    /// Clears any pinned [`NodeId`] selection (called when switching scenes).
    pub(crate) fn clear_selection(&mut self) {
        match &mut self.phase {
            SceneInspectorPhase::Closed => {}
            SceneInspectorPhase::Opening { selected, .. }
            | SceneInspectorPhase::Open { selected }
            | SceneInspectorPhase::Closing { selected, .. } => *selected = None,
        }
    }

    /// Pins `node` in the outliner, or unpins it if already selected.
    pub(crate) fn toggle_select_node(&mut self, node: NodeId) {
        match &mut self.phase {
            SceneInspectorPhase::Closed => {}
            SceneInspectorPhase::Opening { selected, .. }
            | SceneInspectorPhase::Open { selected }
            | SceneInspectorPhase::Closing { selected, .. } => {
                *selected = if *selected == Some(node) {
                    None
                } else {
                    Some(node)
                };
            }
        }
    }

    /// Advances open/close transitions deterministically by `dt` seconds.
    pub(crate) fn step(&mut self, dt: f32) {
        let delta = if dt.is_finite() && dt > 0.0 {
            dt / DRAWER_ANIM_DURATION
        } else {
            0.0
        };
        if delta <= 0.0 {
            return;
        }
        self.phase = match self.phase {
            SceneInspectorPhase::Closed => SceneInspectorPhase::Closed,
            SceneInspectorPhase::Open { selected } => SceneInspectorPhase::Open { selected },
            SceneInspectorPhase::Opening { progress, selected } => {
                let next = progress + delta;
                if next >= 1.0 {
                    SceneInspectorPhase::Open { selected }
                } else {
                    SceneInspectorPhase::Opening {
                        progress: next,
                        selected,
                    }
                }
            }
            SceneInspectorPhase::Closing { progress, selected } => {
                let next = progress - delta;
                if next <= 0.0 {
                    SceneInspectorPhase::Closed
                } else {
                    SceneInspectorPhase::Closing {
                        progress: next,
                        selected,
                    }
                }
            }
        };
    }
}

/// Top-bar toggle pill (`"btn-outliner"`) for the Live Scene Outliner & Inspector drawer.
pub(crate) fn build_outliner_pill(s: &AppState) -> El {
    let active = s.scene_inspector.is_open();
    row()
        .key("btn-outliner")
        .role("button")
        .label(format!(
            "Scene Outliner (F4): {}",
            if active { "open" } else { "closed" }
        ))
        .px(10.5)
        .py(5.5)
        .gap(5.5)
        .center_y()
        .radius(999.0)
        .fill(if active {
            ui_color(0x13222e, 0.92)
        } else {
            ui_color(0x0a0c10, 0.78)
        })
        .border(
            1.0,
            if active {
                ui_color(0x38bdf8, 0.62)
            } else {
                ui_color(0xffe8af, 0.16)
            },
        )
        .hover_fill(ui_color(0xffffff, 0.08))
        .cursor(Cursor::Pointer)
        .box_shadow(glass_shadow())
        .on_press(|s: &mut AppState| s.scene_inspector.toggle())
        .child(
            text("Outliner")
                .font(font_style(10.8, 600.0))
                .color(if active {
                    ui_color(0x7dd3fc, 1.0)
                } else {
                    ui_color(0xedf0f5, 0.94)
                }),
        )
        .child(keycap_pill("F4", active))
}

/// Wraps [`build_scene_inspector_drawer`] with its slide/fade transition for desktop viewports, or
/// returns `None` when [`SceneInspectorPhase::Closed`].
pub(crate) fn maybe_build_wide_drawer(s: &AppState) -> Option<El> {
    if !s.scene_inspector.is_visible() {
        return None;
    }
    let card = build_scene_inspector_drawer(s, HudLayout::Wide);
    let t = s.scene_inspector.eased_opacity();
    if t < 0.999 {
        let alpha = if s.scene_inspector.is_open() {
            t.max(0.08)
        } else {
            t
        };
        Some(
            col()
                .max_h_full()
                .min_h(0.0)
                .pt((1.0 - alpha) * 10.0)
                .opacity(alpha)
                .child(card),
        )
    } else {
        Some(card)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FocusSource {
    Selected,
    Hovered,
    SceneFocus,
}

impl FocusSource {
    const fn badge_label(self) -> &'static str {
        match self {
            Self::Selected => "Pinned",
            Self::Hovered => "Hovered",
            Self::SceneFocus => "Selected",
        }
    }

    const fn badge_hex(self) -> u32 {
        match self {
            Self::Selected => 0x38bdf8,
            Self::Hovered => 0x34d399,
            Self::SceneFocus => 0xffcb52,
        }
    }
}

fn scene_default_selected_node(s: &AppState, scene: &Scene) -> Option<NodeId> {
    if let Some(&outlined) = scene.outlined_nodes().first()
        && scene.graph().is_live(outlined)
    {
        return Some(outlined);
    }
    match s.scene {
        SceneKind::Materials => s
            .gallery
            .swatches
            .get(s.gallery.selected)
            .map(|sw| sw.sphere_node)
            .filter(|&n| scene.graph().is_live(n)),
        SceneKind::Tier1Lab => s
            .lab
            .last_clicked()
            .map(|h| h.node)
            .filter(|&n| scene.graph().is_live(n)),
        SceneKind::Tier3Studio => s
            .tier3
            .selected_hero()
            .and_then(|idx| s.tier3.heroes().get(idx))
            .map(|h| h.node)
            .filter(|&n| scene.graph().is_live(n)),
        _ => None,
    }
}

fn resolve_focused_node(s: &AppState, scene: &Scene) -> Option<(NodeId, FocusSource)> {
    if let Some(sel) = s.scene_inspector.selected_node()
        && scene.graph().is_live(sel)
    {
        return Some((sel, FocusSource::Selected));
    }
    if let Some(hov) = s.hovered_node
        && scene.graph().is_live(hov)
    {
        return Some((hov, FocusSource::Hovered));
    }
    scene_default_selected_node(s, scene).map(|n| (n, FocusSource::SceneFocus))
}

fn node_kind_tag(scene: &Scene, id: NodeId) -> &'static str {
    if scene.meshes().iter().any(|m| m.node == id) {
        "Mesh"
    } else if scene.skinned_meshes().iter().any(|m| m.node == id) {
        "Skin"
    } else if scene.instanced_meshes().iter().any(|m| m.node == id) {
        "Inst"
    } else if scene.lods().iter().any(|l| l.node == id) {
        "LOD"
    } else if scene.lines().iter().any(|l| l.node == id) {
        "Lines"
    } else if scene.points().iter().any(|p| p.node == id) {
        "Pts"
    } else if scene.sprites().iter().any(|s| s.node == id) {
        "Sprite"
    } else {
        "Group"
    }
}

fn node_depth(scene: &Scene, id: NodeId) -> usize {
    let mut depth = 0_usize;
    let mut cur = scene.graph().node(id).and_then(|n| n.parent);
    while let Some(parent) = cur {
        depth = depth.saturating_add(1);
        if depth >= 4 {
            break;
        }
        cur = scene.graph().node(parent).and_then(|n| n.parent);
    }
    depth
}

fn display_node_name(raw: &str, id: NodeId) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        format!("Node #{}", id.index())
    } else {
        trimmed.to_string()
    }
}

fn count_scene_lights(scene: &Scene) -> usize {
    let mut count = usize::from(scene.directional_light.intensity > 0.0);
    count += usize::from(scene.hemisphere_light.is_some_and(|h| h.intensity > 0.0));
    count += scene
        .extra_directional_lights()
        .iter()
        .filter(|l| l.intensity > 0.0)
        .count();
    count += scene
        .point_lights()
        .iter()
        .filter(|l| l.intensity > 0.0)
        .count();
    count += scene
        .spot_lights()
        .iter()
        .filter(|l| l.intensity > 0.0)
        .count();
    count += scene
        .rect_area_lights()
        .iter()
        .filter(|l| l.intensity > 0.0)
        .count();
    count += scene
        .disc_area_lights()
        .iter()
        .filter(|l| l.intensity > 0.0)
        .count();
    count += scene
        .tube_area_lights()
        .iter()
        .filter(|l| l.intensity > 0.0)
        .count();
    count
}

fn stat_mini_tile(key: &str, label: &str, value: String, accent_hex: u32) -> El {
    col()
        .grow(1.0)
        .w(0.0)
        .px(6.0)
        .py(3.0)
        .gap(0.6)
        .radius(6.5)
        .fill(ui_color(0xffffff, 0.038))
        .border(1.0, ui_color(0xffffff, 0.08))
        .child(
            text(label)
                .font(font_style(7.8, 610.0))
                .color(ui_color(0x98a1b2, 0.88)),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(10.0, 680.0))
                .color(ui_color(accent_hex, 1.0)),
        )
}

fn kv_line(key: &str, label: &str, value: String, value_hex: u32) -> El {
    row()
        .w_full()
        .center_y()
        .gap(5.0)
        .child(
            row().w(44.0).child(
                text(label)
                    .font(font_style(9.0, 520.0))
                    .color(ui_color(0x98a1b2, 0.90)),
            ),
        )
        .child(
            text(value)
                .key(key)
                .font(font_style(9.5, 620.0))
                .color(ui_color(value_hex, 0.98))
                .grow(1.0),
        )
}

/// Builds the Live Scene Outliner & Node Transform Inspector drawer card (`"scene-inspector-card"`).
pub(crate) fn build_scene_inspector_drawer(s: &AppState, layout: HudLayout) -> El {
    let scene = s.active_scene();
    let graph = scene.graph();
    let cam = s.camera(s.aspect());
    let subtle_border = ui_color(0xffffff, 0.09);

    let node_count = graph.len();
    let mesh_count = scene.meshes().len()
        + scene.skinned_meshes().len()
        + scene.instanced_meshes().len()
        + scene.batched_meshes().len()
        + scene.lods().len();
    let light_count = count_scene_lights(scene);
    let tex_count = scene.textures().len();

    let fov_label = match cam.projection.vertical_fov_rad() {
        Some(rad) => format!("{:.1}° ({rad:.2} rad)", rad.to_degrees()),
        None => String::from("Orthographic"),
    };

    let header = row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(
            el().size(6.5, 6.5)
                .radius(3.25)
                .fill(ui_color(0x38bdf8, 1.0)),
        )
        .child(
            text("Scene Outliner")
                .key("scene-inspector-title")
                .font(font_style(11.6, 700.0))
                .color(ui_color(0xf5f7fa, 1.0))
                .grow(1.0),
        )
        .child(keycap_pill("F4", true))
        .child(
            row()
                .key("btn-outliner-close")
                .role("button")
                .label("Close Scene Outliner")
                .size(20.0, 20.0)
                .center()
                .radius(6.0)
                .fill(ui_color(0xffffff, 0.06))
                .border(1.0, ui_color(0xffffff, 0.12))
                .hover_fill(ui_color(0xffffff, 0.14))
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut AppState| s.scene_inspector.toggle())
                .child(
                    text("×")
                        .font(font_style(12.0, 620.0))
                        .color(ui_color(0xd8dee9, 0.94)),
                ),
        );

    let stats_row = row()
        .w_full()
        .gap(4.5)
        .child(stat_mini_tile(
            "outliner-stat-nodes",
            "NODES",
            node_count.to_string(),
            0x7dd3fc,
        ))
        .child(stat_mini_tile(
            "outliner-stat-meshes",
            "MESHES",
            mesh_count.to_string(),
            0xf5f7fa,
        ))
        .child(stat_mini_tile(
            "outliner-stat-lights",
            "LIGHTS",
            light_count.to_string(),
            0xffe69c,
        ))
        .child(stat_mini_tile(
            "outliner-stat-tex",
            "TEX",
            tex_count.to_string(),
            0xf5f7fa,
        ));

    let cam_section = col()
        .key("outliner-camera-section")
        .w_full()
        .px(8.0)
        .py(5.5)
        .gap(2.2)
        .radius(8.0)
        .fill(ui_color(0xffffff, 0.032))
        .border(1.0, subtle_border)
        .child(
            text("ACTIVE CAMERA")
                .font(font_style(8.0, 690.0))
                .color(ui_color(0x7dd3fc, 0.92)),
        )
        .child(kv_line(
            "outliner-cam-eye",
            "Eye",
            format!("({:.2}, {:.2}, {:.2})", cam.eye.x, cam.eye.y, cam.eye.z),
            0xf1f5f9,
        ))
        .child(kv_line(
            "outliner-cam-target",
            "Target",
            format!(
                "({:.2}, {:.2}, {:.2})",
                cam.target.x, cam.target.y, cam.target.z
            ),
            0xcbd5e1,
        ))
        .child(kv_line("outliner-cam-fov", "FoV", fov_label, 0xffe69c));

    let focused = resolve_focused_node(s, scene);
    let node_section = match focused {
        Some((nid, source)) => {
            let name = graph.node(nid).map_or_else(
                || format!("Node #{}", nid.index()),
                |n| display_node_name(&n.name, nid),
            );
            let kind = node_kind_tag(scene, nid);
            let world = scene.world_matrix(nid);
            let (scale, rot, pos) = world.to_scale_rotation_translation();
            let (yaw, pitch, roll) = rot.to_euler(EulerRot::YXZ);
            let badge_hex = source.badge_hex();
            col()
                .key("outliner-node-section")
                .w_full()
                .px(8.0)
                .py(5.5)
                .gap(2.4)
                .radius(8.0)
                .fill(ui_color(badge_hex, 0.07))
                .border(1.0, ui_color(badge_hex, 0.34))
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(5.0)
                        .child(
                            text(format!("NODE · {kind} #{}", nid.index()))
                                .font(font_style(8.0, 690.0))
                                .color(ui_color(0x98a1b2, 0.94))
                                .grow(1.0),
                        )
                        .child(
                            row()
                                .px(5.5)
                                .py(1.0)
                                .radius(999.0)
                                .fill(ui_color(badge_hex, 0.18))
                                .border(1.0, ui_color(badge_hex, 0.45))
                                .child(
                                    text(source.badge_label())
                                        .key("outliner-node-source")
                                        .font(font_style(7.9, 660.0))
                                        .color(ui_color(0xf8fafc, 0.98)),
                                ),
                        ),
                )
                .child(
                    text(name)
                        .key("outliner-node-name")
                        .font(font_style(10.6, 670.0))
                        .color(ui_color(0xffe69c, 1.0)),
                )
                .child(kv_line(
                    "outliner-node-pos",
                    "Pos",
                    format!("({:.2}, {:.2}, {:.2})", pos.x, pos.y, pos.z),
                    0xf1f5f9,
                ))
                .child(kv_line(
                    "outliner-node-rot",
                    "Rot°",
                    format!(
                        "({:.1}°, {:.1}°, {:.1}°)",
                        pitch.to_degrees(),
                        yaw.to_degrees(),
                        roll.to_degrees()
                    ),
                    0xcbd5e1,
                ))
                .child(kv_line(
                    "outliner-node-scale",
                    "Scale",
                    format!("({:.2}, {:.2}, {:.2})", scale.x, scale.y, scale.z),
                    0xcbd5e1,
                ))
        }
        None => col()
            .key("outliner-node-section")
            .w_full()
            .px(8.0)
            .py(6.0)
            .gap(2.0)
            .radius(8.0)
            .fill(ui_color(0xffffff, 0.025))
            .border(1.0, subtle_border)
            .child(
                text("INSPECTED NODE")
                    .font(font_style(8.0, 690.0))
                    .color(ui_color(0x98a1b2, 0.88)),
            )
            .child(
                text("Hover 3D or click a node below to inspect its world transform.")
                    .key("outliner-node-empty")
                    .wrap()
                    .font(font_style(9.2, 450.0))
                    .color(ui_color(0x98a1b2, 0.90)),
            ),
    };

    let pinned_id = s.scene_inspector.selected_node();
    let hovered_id = s.hovered_node;
    let mut node_rows = Vec::with_capacity(node_count.min(MAX_OUTLINER_ROWS) + 1);
    for (nid, snode) in graph.iter().take(MAX_OUTLINER_ROWS) {
        let is_pinned = pinned_id == Some(nid);
        let is_hovered = hovered_id == Some(nid);
        let visible = graph.world_visible(nid);
        let depth = node_depth(scene, nid);
        let kind = node_kind_tag(scene, nid);
        let name = display_node_name(&snode.name, nid);

        node_rows.push(
            row()
                .key(format!("outliner-row-{}", nid.index()))
                .role("button")
                .label(format!("{name} ({kind})"))
                .w_full()
                .pl(7.0 + depth as f32 * 9.0)
                .pr(7.0)
                .py(3.4)
                .gap(5.0)
                .center_y()
                .radius(6.5)
                .fill(if is_pinned {
                    ui_color(0x38bdf8, 0.18)
                } else if is_hovered {
                    ui_color(0x34d399, 0.14)
                } else {
                    ui_color(0xffffff, 0.024)
                })
                .border(
                    1.0,
                    if is_pinned {
                        ui_color(0x38bdf8, 0.55)
                    } else if is_hovered {
                        ui_color(0x34d399, 0.42)
                    } else {
                        ui_color(0xffffff, 0.05)
                    },
                )
                .hover_fill(ui_color(0xffffff, 0.08))
                .cursor(Cursor::Pointer)
                .on_press(move |s: &mut AppState| s.scene_inspector.toggle_select_node(nid))
                .child(el().size(4.5, 4.5).radius(2.25).fill(if !visible {
                    ui_color(0x64748b, 0.55)
                } else if is_pinned {
                    ui_color(0x38bdf8, 1.0)
                } else if is_hovered {
                    ui_color(0x34d399, 1.0)
                } else {
                    ui_color(0xffcb52, 0.78)
                }))
                .child(
                    text(name)
                        .font(font_style(9.4, if is_pinned { 640.0 } else { 510.0 }))
                        .color(if !visible {
                            ui_color(0x94a3b8, 0.60)
                        } else if is_pinned {
                            ui_color(0xe0f2fe, 1.0)
                        } else {
                            ui_color(0xe2e8f0, 0.94)
                        })
                        .grow(1.0),
                )
                .child(
                    text(kind)
                        .font(font_style(8.0, 560.0))
                        .color(ui_color(0x98a1b2, 0.85)),
                ),
        );
    }
    if node_count > MAX_OUTLINER_ROWS {
        node_rows.push(
            text(format!(
                "+ {} more scene-graph nodes",
                node_count - MAX_OUTLINER_ROWS
            ))
            .key("outliner-more-count")
            .font(font_style(8.6, 500.0))
            .color(ui_color(0x98a1b2, 0.82)),
        );
    }

    let list_body = col()
        .key("outliner-scroll")
        .w_full()
        .max_h(168.0)
        .gap(2.5)
        .scroll(rune::ScrollSpec::default())
        .children(node_rows);

    let mut card = col()
        .key("scene-inspector-card")
        .px(12.0)
        .py(9.5)
        .gap(6.0)
        .radius(15.0)
        .fill(ui_color(0x080a0f, 0.88))
        .border(1.0, ui_color(0x38bdf8, 0.34))
        .box_shadow(glass_shadow())
        .child(occlude_3d(header))
        .child(occlude_3d(stats_row))
        .child(occlude_3d(cam_section))
        .child(occlude_3d(node_section))
        .child(el().w_full().h(1.0).fill(subtle_border))
        .child(list_body);

    card = if layout == HudLayout::Wide {
        card.w(DRAWER_W).max_h_full().min_h(0.0)
    } else {
        card.w_full().max_w(340.0)
    };

    occlude_3d_scrollable(card)
}

#[cfg(test)]
mod tests {
    use rune::{Env, Mods, Runtime};

    use super::*;
    use crate::{on_key, view};

    fn runtime() -> Runtime<AppState> {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
        rt.on_key = Some(on_key);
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

    #[test]
    fn scene_inspector_state_machine_transitions_and_reverses_cleanly() {
        let mut st = SceneInspectorState::new();
        assert_eq!(st.phase(), SceneInspectorPhase::Closed);
        assert!(!st.is_open());
        assert!(!st.is_visible());
        assert!(!st.is_animating());

        // Toggle Closed -> Opening -> step halfway -> reverse to Closing -> Closed.
        st.toggle();
        assert!(st.is_open());
        assert!(st.is_visible());
        assert!(st.is_animating());

        st.step(DRAWER_ANIM_DURATION * 0.5);
        assert!(matches!(st.phase(), SceneInspectorPhase::Opening { .. }));
        let mid_opacity = st.eased_opacity();
        assert!(mid_opacity > 0.2 && mid_opacity < 0.8);

        // Reverse mid-flight.
        st.toggle();
        assert!(!st.is_open());
        assert!(st.is_visible());
        assert!(matches!(st.phase(), SceneInspectorPhase::Closing { .. }));

        st.step(DRAWER_ANIM_DURATION);
        assert_eq!(st.phase(), SceneInspectorPhase::Closed);
        assert!(!st.is_visible());
        assert!(!st.is_animating());

        // Full open settles strictly to `Open` (`is_animating() == false`).
        st.toggle();
        for _ in 0..20 {
            st.step(1.0 / 60.0);
        }
        assert_eq!(st.phase(), SceneInspectorPhase::Open { selected: None });
        assert!(!st.is_animating());

        st.snap(false);
        assert_eq!(st.phase(), SceneInspectorPhase::Closed);
        st.snap(true);
        assert_eq!(st.phase(), SceneInspectorPhase::Open { selected: None });
    }

    #[test]
    fn outliner_pill_and_f4_toggle_drawer_pin_nodes_and_fit_beside_profiler() {
        let mut rt = runtime();
        // Default closed so existing layouts stay completely clear.
        assert!(!rt.state.scene_inspector.is_visible());
        assert!(rt.find("scene-inspector-card").is_none());
        assert!(rt.find("btn-outliner").is_some());

        // Open via top-bar pill and settle animation.
        click(&mut rt, "btn-outliner");
        assert!(rt.state.scene_inspector.is_open());
        assert!(rt.state.ui_is_animating());
        for _ in 0..20 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.ui_is_animating());
        assert!(rt.find("scene-inspector-card").is_some());
        assert!(rt.find("outliner-stat-nodes").is_some());
        assert!(rt.find("outliner-cam-eye").is_some());
        assert!(rt.find("outliner-cam-fov").is_some());

        // Switch to Materials Studio, turn on F3 profiler too, and click a node row in the outliner.
        rt.state.set_scene(SceneKind::Materials);
        rt.state.show_perf_overlay = true;
        for _ in 0..40 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);

        // Pin row 0 in the outliner and verify decomposed world transform readouts appear.
        let first_id = rt
            .state
            .active_scene()
            .graph()
            .iter()
            .next()
            .map(|(id, _)| id)
            .expect("materials scene has nodes");
        click(&mut rt, &format!("outliner-row-{}", first_id.index()));
        assert_eq!(rt.state.scene_inspector.selected_node(), Some(first_id));
        assert!(rt.find("outliner-node-name").is_some());
        assert!(rt.find("outliner-node-pos").is_some());
        assert!(rt.find("outliner-node-rot").is_some());
        assert!(rt.find("outliner-node-scale").is_some());

        // Verify left outliner, right F3 profiler + scene card, top bar, and bottom dock never overlap on 1408x768.
        let (drawer, _) = rt
            .presented("scene-inspector-card")
            .expect("scene-inspector-card");
        let (perf, _) = rt
            .presented("perf-overlay-card")
            .expect("perf-overlay-card");
        let (dock, _) = rt
            .presented("bottom-glass-dock")
            .expect("bottom-glass-dock");
        assert!(
            drawer[0] + drawer[2] < perf[0],
            "left outliner ({drawer:?}) must sit clear of right profiler ({perf:?})"
        );
        assert!(
            drawer[1] + drawer[3] <= dock[1] + 0.5 && dock[1] + dock[3] <= 768.0,
            "drawer ({drawer:?}) must not push dock ({dock:?}) off 768p viewport"
        );

        // Close via F4 hotkey and verify clean settle back to Closed.
        rt.key(KeyEvent {
            key: Key::Function(4),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.scene_inspector.is_open());
        for _ in 0..20 {
            rt.state.step(1.0 / 60.0);
        }
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(rt.find("scene-inspector-card").is_none());
        assert!(!rt.state.scene_inspector.is_animating());
    }
}
