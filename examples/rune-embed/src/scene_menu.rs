//! Floating scene menu on the left edge: every scene in the catalog, grouped, with its shortcut
//! (`1`–`9`, then the primary modifier with `A`, `B`, `C`, …).

use relic_example_scenes::{SceneGroup, SceneKind};
use relic_rune::prelude::*;

use super::hud::{HudLayout, HudPanel};
use super::{AppState, font_style, glass_shadow, keycap_pill, occlude_3d, ui_color};

const MENU_W: f32 = 138.0;
/// Wider on a phone, where the menu is a panel of its own and its rows are touch targets.
const COMPACT_MENU_W: f32 = 276.0;

/// Element key of `scene`'s menu entry (`tab-<name>`).
pub(crate) fn menu_key(scene: SceneKind) -> String {
    format!("tab-{}", scene.name())
}

/// The scene `ev` is the shortcut for: a number key, or Command (Control off macOS) with a
/// letter. A focused text field takes the keys it uses first, so typing and ⌘A / ⌘C in a field
/// never get here; the modifier letters it has no use for do, and with `typing` set they are
/// not shortcuts either, so ⌘B in a field does not leave the scene.
pub(crate) fn shortcut_scene(ev: &KeyEvent, typing: bool) -> Option<SceneKind> {
    match &ev.key {
        Key::Text(key) => key.parse().ok().and_then(SceneKind::from_digit),
        Key::Command(letter) if !typing => SceneKind::from_letter(*letter),
        _ => None,
    }
}

fn menu_item(scene: SceneKind, active: bool, layout: HudLayout) -> El {
    let compact = layout == HudLayout::Compact;
    let label = scene.label();
    let shortcut = scene
        .shortcut()
        .map(|shortcut| shortcut.label(cfg!(target_os = "macos")));
    let ink = if active {
        ui_color(0xffe8a3, 1.0)
    } else {
        ui_color(0xb0b8c6, 0.90)
    };
    let mut item = row()
        .key(menu_key(scene))
        .role("button")
        .label(match &shortcut {
            Some(shortcut) => format!("{label} ({shortcut})"),
            None => label.to_string(),
        })
        .w_full()
        .px(if compact { 12.0 } else { 8.0 })
        .py(if compact { 10.0 } else { 4.6 })
        .gap(5.0)
        .center_y()
        .radius(8.0)
        .fill(if active {
            ui_color(0xffcb52, 0.19)
        } else {
            Color::TRANSPARENT
        })
        .border(
            1.0,
            if active {
                ui_color(0xffcb52, 0.58)
            } else {
                Color::TRANSPARENT
            },
        )
        .hover_fill(if active {
            ui_color(0xffcb52, 0.26)
        } else {
            ui_color(0xffffff, 0.06)
        })
        .cursor(Cursor::Pointer)
        .on_press(move |s: &mut AppState| {
            s.set_scene(scene);
            // On a phone the menu covers the view: picking a scene is the reason to close it.
            if s.panel == HudPanel::Scenes {
                s.panel = HudPanel::Closed;
            }
        })
        .child(
            text(label)
                .font(font_style(
                    if compact { 13.0 } else { 11.2 },
                    if active { 640.0 } else { 540.0 },
                ))
                .color(ink)
                .grow(1.0),
        );
    if let Some(shortcut) = shortcut.filter(|_| !compact) {
        item = item.child(keycap_pill(&shortcut, active));
    }
    item
}

/// The grouped scene list, generated from [`SceneKind::all`].
pub(crate) fn build_scene_menu(s: &AppState, layout: HudLayout) -> El {
    let mut menu = col()
        .key("scene-menu")
        .w(match layout {
            HudLayout::Wide => MENU_W,
            HudLayout::Compact => COMPACT_MENU_W,
        })
        .px(5.5)
        .py(7.0)
        .gap(1.5)
        .radius(15.0)
        .fill(ui_color(0x0a0c10, 0.78))
        .border(1.0, ui_color(0xffe8af, 0.16))
        .box_shadow(glass_shadow());
    for (i, group) in SceneGroup::ALL.into_iter().enumerate() {
        if i > 0 {
            menu = menu.child(el().w_full().h(1.0).my(4.0).fill(ui_color(0xffffff, 0.10)));
        }
        menu = menu.child(
            row().px(8.0).pb(2.5).child(
                text(group.label().to_ascii_uppercase())
                    .font(font_style(8.6, 660.0))
                    .color(ui_color(0x98a1b2, 0.85)),
            ),
        );
        for scene in SceneKind::all().filter(|scene| scene.group() == group) {
            menu = menu.child(menu_item(scene, s.scene == scene, layout));
        }
    }
    occlude_3d(menu)
}
