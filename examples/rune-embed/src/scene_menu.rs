//! Floating scene menu on the left edge: every scene in the catalog, grouped, with its shortcut
//! (`1`–`9`, then the primary modifier with `A`, `B`, `C`, …).

use relic_example_scenes::{SceneGroup, SceneKind};
use relic_rune::prelude::*;

use super::hud::{HudLayout, HudPanel, occlude_3d_scrollable};
use super::{AppState, font_style, glass_shadow, keycap_pill, ui_color};

/// The least width of the desktop menu, which otherwise takes the width of its widest entry:
/// the longest label and keycap differ by platform (`⌘E` against `Ctrl+E`) and by catalog.
const MIN_MENU_W: f32 = 138.0;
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

/// Element key of the keycap in `scene`'s menu entry.
fn keycap_key(scene: SceneKind) -> String {
    format!("tab-{}-keycap", scene.name())
}

fn menu_item(scene: SceneKind, active: bool, layout: HudLayout, mac: bool) -> El {
    let compact = layout == HudLayout::Compact;
    let label = scene.label();
    let shortcut = scene.shortcut().map(|shortcut| shortcut.label(mac));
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
        .py(if compact { 10.0 } else { 2.0 })
        .gap(if compact { 5.0 } else { 10.0 })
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
        item = item.child(keycap_pill(&shortcut, active).key(keycap_key(scene)));
    }
    item
}

/// The grouped scene list, generated from [`SceneKind::all`].
pub(crate) fn build_scene_menu(s: &AppState, layout: HudLayout) -> El {
    scene_menu(s, layout, cfg!(target_os = "macos"))
}

/// [`build_scene_menu`] with the keycaps of a Mac (`mac`) or of any other platform.
fn scene_menu(s: &AppState, layout: HudLayout, mac: bool) -> El {
    let menu = col().key("scene-menu");
    let mut menu = match layout {
        HudLayout::Wide => menu
            .min_w(MIN_MENU_W)
            .max_h_full()
            .scroll(rune::ScrollSpec::default()),
        HudLayout::Compact => menu.w(COMPACT_MENU_W),
    }
    .px(5.5)
    .py(6.0)
    .gap(1.0)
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
            menu = menu.child(menu_item(scene, s.scene == scene, layout, mac));
        }
    }
    occlude_3d_scrollable(menu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    type View = fn(&AppState, &mut Cx<AppState>) -> El;

    fn mac_menu(s: &AppState, _: &mut Cx<AppState>) -> El {
        row().child(scene_menu(s, HudLayout::Wide, true))
    }

    fn other_menu(s: &AppState, _: &mut Cx<AppState>) -> El {
        row().child(scene_menu(s, HudLayout::Wide, false))
    }

    #[test]
    fn every_desktop_entry_keeps_its_label_and_keycap_inside_the_menu() {
        let views: [(bool, View); 2] = [(true, mac_menu), (false, other_menu)];
        for (mac, view) in views {
            let env = Env {
                system_dark: true,
                scale: 2.0,
            };
            let mut rt = Runtime::new(AppState::default(), view, (1408.0, 768.0), env);
            rt.frame(0.0);
            let ([menu_x, _, menu_w, _], _) = rt.presented("scene-menu").expect("the menu");
            assert!(menu_w >= MIN_MENU_W);
            for scene in SceneKind::all() {
                let ([row_x, _, row_w, _], _) =
                    rt.presented(&menu_key(scene)).expect("an entry per scene");
                assert!(
                    row_x >= menu_x && row_x + row_w <= menu_x + menu_w,
                    "{scene:?}'s entry stays inside the menu (mac: {mac})"
                );
                let Some(([cap_x, _, cap_w, _], _)) = rt.presented(&keycap_key(scene)) else {
                    continue;
                };
                assert!(
                    cap_x + cap_w <= row_x + row_w,
                    "{scene:?}'s keycap ends at {} past its entry's {} (mac: {mac})",
                    cap_x + cap_w,
                    row_x + row_w
                );
            }
        }
    }
}
