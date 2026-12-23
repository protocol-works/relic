//! Right-hand panel for a feature scene, generated from its
//! [`FeatureInfo`](relic_example_scenes::FeatureInfo) and the controls it
//! declares: title, explanation, readouts, then one widget per [`Control`].

use std::collections::HashMap;
use std::path::Path;

use relic_example_scenes::{Control, ControlInput, ControlKind, FeatureDeck, FeatureId};
use relic_rune::prelude::*;
use rune::{FileDialogOptions, TextEdit, Tx, edit_access, text_input};

use super::hud::{HudLayout, occlude_3d_scrollable};
use super::{
    AppState, font_style, glass_shadow, occlude_3d, postfx_toggle_row, seg_pill, slider_widget,
    stat_chip, ui_color,
};

const TRACK_W: f32 = 264.0;
/// Choice options per row once a list is too long for a single row.
const CHOICE_COLUMNS: usize = 3;

/// Element key of `control` in the panel of `id` (`feature-<scene>-<control>`).
pub(crate) fn control_key(id: FeatureId, control: &str) -> String {
    format!("feature-{}-{control}", id.info().id)
}

/// Panel state that lives in the app rather than in a scene: the editing state of text fields
/// and the outcome of the last file the panel saved.
#[derive(Debug, Default)]
pub(crate) struct PanelState {
    edits: HashMap<(FeatureId, &'static str), TextEdit>,
    notice: Option<(FeatureId, String)>,
}

impl PanelState {
    /// What the panel last reported for scene `id`. A report belongs to the scene that was
    /// open when it was made and is not shown on another.
    fn notice_for(&self, id: FeatureId) -> Option<String> {
        self.notice
            .as_ref()
            .filter(|(scene, _)| *scene == id)
            .map(|(_, text)| text.clone())
    }
}

/// The text a scene currently reports for its text control `control`.
fn scene_text(features: &FeatureDeck, id: FeatureId, control: &str) -> String {
    features
        .get(id)
        .controls()
        .into_iter()
        .find_map(|c| match c.kind {
            ControlKind::Text { value, .. } if c.id == control => Some(value),
            _ => None,
        })
        .unwrap_or_default()
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

impl AppState {
    /// Routes a panel interaction to feature scene `id`.
    pub(crate) fn apply_feature(
        &mut self,
        id: FeatureId,
        control: &'static str,
        input: ControlInput<'_>,
    ) {
        self.feature_ui.notice = None;
        self.features.get_mut(id).apply(control, input);
        self.refresh_cpu_render_stats();
    }

    /// Editing state of text control `control`, created from the scene's text on first use.
    fn feature_edit(&mut self, id: FeatureId, control: &'static str) -> &mut TextEdit {
        let features = &self.features;
        self.feature_ui
            .edits
            .entry((id, control))
            .or_insert_with(|| TextEdit::new(scene_text(features, id, control)))
    }

    /// Sends what a text field now holds to its scene.
    fn commit_feature_text(&mut self, id: FeatureId, control: &'static str) {
        let text = self.feature_edit(id, control).text.clone();
        self.apply_feature(id, control, ControlInput::Text(&text));
    }

    /// Asks where to save the file `control` exports, then writes it.
    fn save_feature_file(&mut self, id: FeatureId, control: &'static str, tx: &mut Tx) {
        let Some(export) = self.features.get(id).export(control) else {
            return;
        };
        let extension = Path::new(&export.file_name)
            .extension()
            .map(|extension| extension.to_string_lossy().into_owned());
        let mut options = FileDialogOptions {
            title: "Export".into(),
            file_name: Some(export.file_name.clone()),
            ..Default::default()
        };
        if let Some(extension) = &extension {
            options = options.filter(extension.to_ascii_uppercase(), &[extension.as_str()]);
        }
        tx.save_file(options, move |s: &mut Self, result, _| {
            let report = match result {
                Ok(Some(path)) => Some(match std::fs::write(&path, &export.bytes) {
                    Ok(()) => format!(
                        "Saved {} ({:.1} KB)",
                        file_name(&path),
                        export.bytes.len() as f32 / 1024.0
                    ),
                    Err(error) => format!("Could not save {}: {error}", file_name(&path)),
                }),
                Ok(None) => None,
                Err(error) => Some(format!("No save dialog: {error}")),
            };
            s.feature_ui.notice = report.map(|text| (id, text));
        });
    }

    /// Asks for a file with one of `extensions` and hands it to `control`.
    fn open_feature_file(
        id: FeatureId,
        control: &'static str,
        label: &str,
        extensions: &'static [&'static str],
        tx: &mut Tx,
    ) {
        let options = FileDialogOptions {
            title: "Import".into(),
            ..Default::default()
        }
        .filter(label.trim_end_matches('…'), extensions);
        tx.open_file(options, move |s: &mut Self, result, _| match result {
            Ok(Some(path)) => s.apply_feature(id, control, ControlInput::File(&path)),
            Ok(None) => {}
            Err(error) => s.feature_ui.notice = Some((id, format!("No open dialog: {error}"))),
        });
    }
}

/// A full-width push button in the panel's style.
fn panel_button(key: String, label: &str) -> El {
    row()
        .key(key)
        .role("button")
        .label(label)
        .w_full()
        .py(5.5)
        .center()
        .radius(8.0)
        .fill(ui_color(0xffffff, 0.05))
        .border(1.0, ui_color(0xffffff, 0.10))
        .hover_fill(ui_color(0xffffff, 0.10))
        .cursor(Cursor::Pointer)
        .child(control_label(label))
}

fn control_label(label: &str) -> El {
    text(label)
        .font(font_style(10.5, 580.0))
        .color(ui_color(0xedf0f5, 0.94))
}

fn control_widget(s: &AppState, id: FeatureId, control: &Control) -> El {
    let key = control_key(id, control.id);
    let name = control.id;
    match control.kind {
        ControlKind::Text { ref value, max_len } => {
            let fresh;
            let edit = match s.feature_ui.edits.get(&(id, name)) {
                Some(edit) => edit,
                None => {
                    fresh = TextEdit::new(value.as_str());
                    &fresh
                }
            };
            let field = text_input(edit, font_style(11.0, 520.0))
                .key(key)
                .label(control.label)
                .single_line()
                .max_len(max_len)
                .grow(1.0)
                .color(ui_color(0xf5f7fa, 1.0))
                .placeholder(control.hint, ui_color(0x98a1b2, 0.75))
                .on_edit(edit_access(move |s: &mut AppState| {
                    s.feature_edit(id, name)
                }))
                .on_input_change(move |s: &mut AppState, _: &mut Tx| {
                    s.commit_feature_text(id, name);
                })
                .on_submit(|_: &mut AppState, tx: &mut Tx| tx.blur());
            col()
                .w_full()
                .gap(3.0)
                .child(control_label(control.label))
                .child(
                    row()
                        .w_full()
                        .px(8.0)
                        .py(5.0)
                        .radius(8.0)
                        .fill(ui_color(0x000000, 0.28))
                        .border(1.0, ui_color(0xffe8af, 0.24))
                        .cursor(Cursor::Text)
                        .child(field),
                )
        }
        ControlKind::SaveFile => panel_button(key, control.label)
            .on_press(move |s: &mut AppState, tx: &mut Tx| s.save_feature_file(id, name, tx)),
        ControlKind::OpenFile { extensions } => {
            let label = control.label;
            panel_button(key, label).on_press(move |_: &mut AppState, tx: &mut Tx| {
                AppState::open_feature_file(id, name, label, extensions, tx);
            })
        }
        ControlKind::Slider { value, min, max } => {
            let span = (max - min).max(f32::EPSILON);
            slider_widget(
                &key,
                control.label,
                format!("{value:.2}"),
                (value - min) / span,
                TRACK_W,
                move |s: &mut AppState, frac| {
                    let value = min + span * frac.clamp(0.0, 1.0);
                    s.apply_feature(id, name, ControlInput::Slider(value));
                },
            )
        }
        ControlKind::Toggle { on } => postfx_toggle_row(
            &key,
            control.label,
            control.hint,
            on,
            move |s: &mut AppState| {
                s.apply_feature(id, name, ControlInput::Toggle(!on));
            },
        ),
        ControlKind::Choice { options, selected } => {
            let mut group = col().w_full().gap(3.0).child(control_label(control.label));
            // Up to four short options share one row; longer labels wrap to two or three columns so
            // pill text never collides across neighboring segments.
            let max_opt_len = options.iter().map(|opt| opt.len()).max().unwrap_or(0);
            let columns = if max_opt_len >= 12 || (options.len() == 4 && max_opt_len >= 9) {
                2
            } else if options.len() <= 4 {
                options.len().max(1)
            } else {
                CHOICE_COLUMNS
            };
            for (row_index, chunk) in options.chunks(columns).enumerate() {
                let mut pills = row().w_full().gap(4.0);
                for (column, option) in chunk.iter().enumerate() {
                    let index = row_index * columns + column;
                    pills = pills.child(seg_pill(
                        &format!("{key}-{index}"),
                        option,
                        index == selected,
                        move |s: &mut AppState| {
                            s.apply_feature(id, name, ControlInput::Choice(index));
                        },
                    ));
                }
                group = group.child(pills);
            }
            if !control.hint.is_empty() {
                group = group.child(
                    text(control.hint)
                        .key(format!("{key}-hint"))
                        .wrap()
                        .font(font_style(9.0, 440.0))
                        .color(ui_color(0x98a1b2, 0.90)),
                );
            }
            group
        }
        ControlKind::Action => panel_button(key, control.label)
            .on_press(move |s: &mut AppState| s.apply_feature(id, name, ControlInput::Action)),
    }
}

/// Floating obsidian-glass panel for feature scene `id`.
///
/// On wide desktop viewports, the card is height-bounded (`max_h_full`) and scrolls internally so
/// tall control lists (such as `audio-pulse` or `stereo-xr`) never push the bottom dock off-screen.
pub(crate) fn build_feature_card(s: &AppState, id: FeatureId, layout: HudLayout) -> El {
    let info = id.info();
    let scene = s.features.get(id);
    let subtle_border = ui_color(0xffffff, 0.10);

    let mut card = col()
        .key("feature-card")
        .w(TRACK_W + 28.0)
        .px(14.0)
        .py(10.0)
        .gap(6.0)
        .radius(15.0)
        .fill(ui_color(0x090b10, 0.86))
        .border(1.0, ui_color(0xffe8af, 0.20))
        .box_shadow(glass_shadow())
        .child(
            text(info.title)
                .key("feature-title")
                .font(font_style(12.0, 680.0))
                .color(ui_color(0xf5f7fa, 1.0)),
        )
        .child(
            text(info.summary)
                .key("feature-summary")
                .wrap()
                .font(font_style(9.8, 440.0))
                .color(ui_color(0x98a1b2, 0.95)),
        );

    let readouts = scene.readouts();
    if !readouts.is_empty() {
        let max_len = readouts.iter().map(|r| r.value.len()).max().unwrap_or(0);
        let cols = if max_len > 16 {
            1
        } else if max_len > 10 {
            2
        } else {
            3
        };
        let mut grid = col().w_full().gap(5.0);
        for chunk in readouts.chunks(cols) {
            let mut chips = row().w_full().gap(5.0);
            for readout in chunk {
                let key = format!("feature-readout-{}", readout.label.to_ascii_lowercase());
                chips = chips.child(stat_chip(&key, readout.label, readout.value.clone()));
            }
            grid = grid.child(chips);
        }
        card = card.child(grid);
    }

    let controls = scene.controls();
    if !controls.is_empty() {
        card = card.child(el().w_full().h(1.0).fill(subtle_border));
    }
    for control in &controls {
        card = card.child(control_widget(s, id, control));
    }
    // The outcome of the last file action: what the panel saved, or what the scene imported.
    if let Some(status) = s.feature_ui.notice_for(id).or_else(|| scene.status()) {
        card = card.child(
            text(status)
                .key("feature-status")
                .wrap()
                .font(font_style(9.4, 500.0))
                .color(ui_color(0xffe69c, 0.95)),
        );
    }
    if layout == HudLayout::Wide {
        occlude_3d_scrollable(card.max_h_full().scroll(rune::ScrollSpec::default()))
    } else {
        occlude_3d(card)
    }
}

#[cfg(test)]
mod tests {
    use relic_example_scenes::SceneKind;
    use rune::{Env, Mods, Runtime};

    use super::*;
    use crate::scene_menu::menu_key;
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

    fn pick_scene(rt: &mut Runtime<AppState>, scene: SceneKind) {
        if rt.state.panel != super::super::hud::HudPanel::Scenes {
            click(rt, "btn-scenes");
        }
        click(rt, crate::scene_menu::scene_category(scene).filter_key());
        click(rt, &menu_key(scene));
    }

    fn first_feature() -> FeatureId {
        FeatureId::all().next().expect("a registered feature scene")
    }

    fn kind_of(rt: &Runtime<AppState>, id: FeatureId, control: &str) -> ControlKind {
        rt.state
            .features
            .get(id)
            .controls()
            .into_iter()
            .find(|c| c.id == control)
            .unwrap_or_else(|| panic!("no control {control}"))
            .kind
    }

    #[test]
    fn menu_lists_the_whole_catalog_and_opens_feature_scenes_by_click_or_number_key() {
        let mut rt = runtime();
        click(&mut rt, "btn-scenes");
        for scene in SceneKind::all() {
            assert!(
                rt.find(&menu_key(scene)).is_some(),
                "{} is missing from the scene menu",
                scene.name()
            );
        }
        assert!(rt.find("feature-card").is_none());

        let id = first_feature();
        let scene = SceneKind::Feature(id);
        pick_scene(&mut rt, scene);
        assert_eq!(rt.state.scene, scene);
        assert!(rt.find("feature-card").is_some());
        assert!(rt.find("feature-summary").is_some());

        pick_scene(&mut rt, SceneKind::Materials);
        assert_eq!(rt.state.scene, SceneKind::Materials);
        assert!(rt.find("feature-card").is_none());

        let digit = scene
            .digit()
            .expect("the first feature scene has a number key");
        rt.key(KeyEvent {
            key: Key::Text(digit.to_string()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.scene, scene);
    }

    #[test]
    fn every_declared_control_gets_a_widget_that_drives_its_scene() {
        let mut rt = runtime();
        for id in FeatureId::all() {
            pick_scene(&mut rt, SceneKind::Feature(id));
            // Let the card finish sliding to its new height before measuring a widget in it.
            // Settled means unmoved for a quarter second, so a slide that starts late still counts.
            let mut card = rt.presented("feature-card");
            let mut still = 0;
            for _ in 0..600 {
                rt.frame(1.0 / 60.0);
                let now = rt.presented("feature-card");
                still = if now == card { still + 1 } else { 0 };
                card = now;
                if still >= 15 {
                    break;
                }
            }
            for control in rt.state.features.get(id).controls() {
                let key = control_key(id, control.id);
                // Tall feature cards scroll inside the 768p viewport: scroll the target control
                // into the visible card clip before interacting with it.
                if let (Some((card_rect, _)), Some((ctrl_rect, _))) =
                    (rt.presented("feature-card"), rt.presented(&key))
                {
                    let overflow = (ctrl_rect[1] + ctrl_rect[3]) - (card_rect[1] + card_rect[3]);
                    if overflow > 0.0 {
                        rt.wheel_event(rune::WheelEvent::new(0.0, -(overflow + 32.0)).at(
                            card_rect[0] + card_rect[2] * 0.5,
                            card_rect[1] + card_rect[3] * 0.5,
                        ));
                        rt.frame(1.0 / 60.0);
                    }
                }
                match control.kind {
                    ControlKind::Slider { min, max, .. } => {
                        let (rect, _) = rt.presented(&key).expect("slider presented");
                        let y = rect[1] + rect[3] * 0.5;
                        rt.pointer_down(rect[0] + 4.0, y);
                        rt.frame(1.0 / 60.0);
                        rt.pointer_move(rect[0] + rect[2] * 0.75, y);
                        rt.frame(1.0 / 60.0);
                        rt.pointer_up(rect[0] + rect[2] * 0.75, y);
                        rt.frame(1.0 / 60.0);
                        let ControlKind::Slider { value, .. } = kind_of(&rt, id, control.id) else {
                            panic!("{key} is no longer a slider");
                        };
                        let expected = min + (max - min) * 0.75;
                        assert!(
                            (value - expected).abs() < (max - min) * 0.03,
                            "{key}: dragged to ~{expected}, scene reports {value}"
                        );

                        // Two positions half a track apart differ by half the declared range,
                        // so the panel maps the track onto `min..=max` rather than `0..=1`.
                        let mut at = [0.0_f32; 2];
                        for (value, frac) in at.iter_mut().zip([0.25, 0.75]) {
                            let x = rect[0] + rect[2] * frac;
                            rt.pointer_down(x, y);
                            rt.frame(1.0 / 60.0);
                            rt.pointer_up(x, y);
                            rt.frame(1.0 / 60.0);
                            let ControlKind::Slider { value: now, .. } =
                                kind_of(&rt, id, control.id)
                            else {
                                panic!("{key} is no longer a slider");
                            };
                            *value = now;
                        }
                        let travelled = at[1] - at[0];
                        assert!(
                            (travelled - (max - min) * 0.5).abs() < (max - min) * 0.01,
                            "{key}: half the track moved the value by {travelled}"
                        );
                    }
                    ControlKind::Toggle { on } => {
                        click(&mut rt, &key);
                        assert_eq!(
                            kind_of(&rt, id, control.id),
                            ControlKind::Toggle { on: !on }
                        );
                    }
                    ControlKind::Choice { options, selected } => {
                        // Every option, ending away from the starting one.
                        for step in 1..=options.len() {
                            let next = (selected + step + 1) % options.len();
                            click(&mut rt, &format!("{key}-{next}"));
                            assert_eq!(
                                kind_of(&rt, id, control.id),
                                ControlKind::Choice {
                                    options,
                                    selected: next
                                },
                                "{key}: option {next}"
                            );
                        }
                    }
                    // Checked below, once every other control has been moved.
                    ControlKind::Action => assert!(rt.find(&key).is_some(), "{key} has no button"),
                    // Typing has a test of its own below.
                    ControlKind::Text { .. } => assert!(rt.find(&key).is_some()),
                    ControlKind::SaveFile | ControlKind::OpenFile { .. } => {
                        click(&mut rt, &key);
                        assert!(rt.file_dialog().is_some(), "{key} opens a file dialog");
                        rt.resolve_file_dialog(None).expect("cancel the dialog");
                        rt.frame(1.0 / 60.0);
                        assert!(rt.file_dialog().is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn the_panel_shows_every_readout_and_its_reset_button_reaches_the_scene() {
        let mut rt = runtime();
        let id = FeatureId::parse("primitives").expect("primitives is registered");
        pick_scene(&mut rt, SceneKind::Feature(id));
        for readout in rt.state.features.get(id).readouts() {
            let key = format!("feature-readout-{}", readout.label.to_ascii_lowercase());
            assert!(rt.find(&key).is_some(), "readout {key} is not shown");
        }

        let fresh = rt.state.features.get(id).controls();
        click(&mut rt, &control_key(id, "wireframe"));
        click(&mut rt, &control_key(id, "spin"));
        assert_ne!(rt.state.features.get(id).controls(), fresh);
        click(&mut rt, &control_key(id, "reset"));
        assert_eq!(rt.state.features.get(id).controls(), fresh);
    }

    #[test]
    fn the_host_renders_and_steps_the_feature_scene_that_is_shown() {
        let mut rt = runtime();
        let id = FeatureId::parse("primitives").expect("primitives is registered");
        pick_scene(&mut rt, SceneKind::Feature(id));
        assert!(
            std::ptr::eq(rt.state.active_scene(), rt.state.features.get(id).scene()),
            "the viewport renders another scene"
        );

        let poses = |scene: &Scene| -> Vec<Mat4> {
            scene
                .meshes()
                .iter()
                .map(|mesh| scene.world_matrix(mesh.node))
                .collect()
        };
        let before = poses(rt.state.active_scene());
        assert!(!before.is_empty());
        rt.state.step(0.1);
        assert_ne!(
            poses(rt.state.active_scene()),
            before,
            "the turntable did not advance"
        );
    }

    #[test]
    fn a_feature_scene_that_stops_animating_lets_the_viewport_rest() {
        let mut rt = runtime();
        let id = FeatureId::parse("primitives").expect("primitives is registered");
        pick_scene(&mut rt, SceneKind::Feature(id));
        for _ in 0..600 {
            rt.state.step(1.0 / 60.0);
        }
        assert!(
            rt.state.is_moving(),
            "the turntable keeps the scene animating"
        );

        click(&mut rt, &control_key(id, "spin"));
        for _ in 0..600 {
            rt.state.step(1.0 / 60.0);
        }
        assert!(
            !rt.state.is_moving(),
            "with the turntable off the scene is at rest"
        );
    }

    fn press(rt: &mut Runtime<AppState>, key: Key, cmd: bool) {
        rt.key(KeyEvent {
            key,
            mods: Mods {
                cmd,
                ..Mods::default()
            },
        });
        rt.frame(1.0 / 60.0);
    }

    fn open(rt: &mut Runtime<AppState>, name: &str) -> FeatureId {
        let id = FeatureId::parse(name).unwrap_or_else(|| panic!("{name} is not registered"));
        pick_scene(rt, SceneKind::Feature(id));
        id
    }

    #[test]
    fn scenes_past_the_ninth_open_on_the_primary_modifier_and_a_letter() {
        let mut rt = runtime();
        let scenes: Vec<_> = SceneKind::all().collect();
        assert!(scenes.len() > 9);
        let letters = relic_example_scenes::SceneShortcut::LETTERS;
        for (&scene, letter) in scenes[9..].iter().zip(letters) {
            let letter = letter.to_ascii_lowercase();
            press(&mut rt, Key::Command(letter), true);
            assert_eq!(rt.state.scene, scene, "primary modifier + {letter}");
            press(&mut rt, Key::Text("1".into()), false);
            assert_eq!(rt.state.scene, SceneKind::Sculpture);
        }
        // The same letter typed without the modifier is not a scene shortcut.
        press(&mut rt, Key::Text("a".into()), false);
        assert_eq!(rt.state.scene, SceneKind::Sculpture);
    }

    #[test]
    fn a_text_control_is_typed_into_and_keeps_its_keys_from_the_app_shortcuts() {
        let mut rt = runtime();
        let id = open(&mut rt, "text");
        let scene = rt.state.scene;
        let key = control_key(id, "text");
        let text_of = |rt: &Runtime<AppState>| scene_text(&rt.state.features, id, "text");
        let before = text_of(&rt);
        let bloom = rt.state.postfx_config.bloom.enabled;

        click(&mut rt, &key);
        // "b" toggles bloom, "1" and the modifier letters switch scenes: none may fire here.
        for typed in ["b", "1"] {
            press(&mut rt, Key::Text(typed.into()), false);
        }
        assert_eq!(text_of(&rt), format!("{before}b1"));
        assert_eq!(rt.state.postfx_config.bloom.enabled, bloom);
        assert_eq!(rt.state.scene, scene);
        press(&mut rt, Key::Command('a'), true);
        assert_eq!(rt.state.scene, scene, "select-all stays in the field");

        // With everything selected, typing replaces the text.
        press(&mut rt, Key::Text("Z".into()), false);
        assert_eq!(text_of(&rt), "Z");
        press(&mut rt, Key::Backspace, false);
        assert_eq!(text_of(&rt), "");

        // Return hands the keyboard back to the app.
        press(&mut rt, Key::Enter, false);
        press(&mut rt, Key::Text("b".into()), false);
        assert_eq!(text_of(&rt), "");
        assert_eq!(rt.state.postfx_config.bloom.enabled, !bloom);
    }

    #[test]
    fn export_saves_a_file_that_import_brings_back_as_the_source() {
        let dir = std::env::temp_dir().join(format!("relic-panel-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create a scratch directory");
        let mut rt = runtime();
        let id = open(&mut rt, "gltf-export");
        assert!(rt.find("feature-status").is_none());

        click(&mut rt, &control_key(id, "export"));
        let suggested = rt
            .file_dialog()
            .and_then(|(_, options)| options.file_name.clone())
            .expect("a save dialog with a suggested name");
        let path = dir.join(&suggested);
        rt.resolve_file_dialog(Some(path.clone())).expect("answer");
        rt.frame(1.0 / 60.0);
        rt.frame(1.0 / 60.0);
        let saved = std::fs::read(&path).expect("the export was written");
        assert_eq!(&saved[..4], b"glTF");
        assert!(rt.find("feature-status").is_some(), "the save is reported");

        let reset = control_key(id, "reset");
        assert!(rt.find(&reset).is_none());
        click(&mut rt, &control_key(id, "import"));
        rt.resolve_file_dialog(Some(path)).expect("answer");
        rt.frame(1.0 / 60.0);
        rt.frame(1.0 / 60.0);
        assert_eq!(
            rt.state.features.get(id).status().as_deref(),
            Some(format!("Showing {suggested}").as_str())
        );
        // The imported source offers a way back, and takes it.
        click(&mut rt, &reset);
        assert!(rt.find(&reset).is_none());
        assert!(rt.state.features.get(id).status().is_none());

        #[expect(
            clippy::let_underscore_must_use,
            reason = "best-effort cleanup of temp test directory"
        )]
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_save_that_fails_says_so_and_the_notice_goes_with_the_scene() {
        let mut rt = runtime();
        let id = open(&mut rt, "gltf-export");
        let status = |rt: &Runtime<AppState>| rt.state.feature_ui.notice_for(id);

        // A folder that does not exist cannot be written into.
        let missing = std::env::temp_dir()
            .join(format!("relic-panel-missing-{}", std::process::id()))
            .join("out.glb");
        click(&mut rt, &control_key(id, "export"));
        rt.resolve_file_dialog(Some(missing)).expect("answer");
        rt.frame(1.0 / 60.0);
        let notice = status(&rt).expect("the failure is reported");
        assert!(notice.starts_with("Could not save out.glb"), "{notice}");
        assert!(rt.find("feature-status").is_some());

        // Operating a control clears it.
        click(&mut rt, &format!("{}-1", control_key(id, "format")));
        assert_eq!(status(&rt), None);

        // A successful save is reported, and the report does not follow into another scene.
        let dir = std::env::temp_dir().join(format!("relic-panel-notice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        click(&mut rt, &control_key(id, "export"));
        rt.resolve_file_dialog(Some(dir.join("out.gltf")))
            .expect("answer");
        rt.frame(1.0 / 60.0);
        let notice = status(&rt).expect("the save is reported");
        #[expect(
            clippy::let_underscore_must_use,
            reason = "best-effort cleanup of temp test directory"
        )]
        let _ = std::fs::remove_dir_all(&dir);
        assert!(notice.starts_with("Saved out.gltf"), "{notice}");

        let text = open(&mut rt, "text");
        assert_eq!(rt.state.feature_ui.notice_for(text), None);
        assert!(rt.find("feature-status").is_none());
    }

    #[test]
    fn a_choice_shows_its_hint_line() {
        let mut rt = runtime();
        let id = open(&mut rt, "camera-rigs");
        let hinted = rt
            .state
            .features
            .get(id)
            .controls()
            .into_iter()
            .find(|c| matches!(c.kind, ControlKind::Choice { .. }) && !c.hint.is_empty())
            .expect("the rig choice explains the selected rig");
        let key = format!("{}-hint", control_key(id, hinted.id));
        assert!(rt.find(&key).is_some(), "{key} is not shown");
    }

    #[test]
    fn modifier_letters_a_text_field_does_not_use_stay_out_of_the_scene_shortcuts() {
        let mut rt = runtime();
        let id = open(&mut rt, "text");
        let scene = rt.state.scene;
        click(&mut rt, &control_key(id, "text"));
        let letters = SceneKind::all().count().saturating_sub(9);
        for letter in relic_example_scenes::SceneShortcut::LETTERS
            .iter()
            .take(letters.max(3))
            .map(|c| c.to_ascii_lowercase())
            .filter(|&c| !matches!(c, 'a' | 'c' | 'v' | 'x' | 'z'))
        {
            press(&mut rt, Key::Command(letter), true);
            assert_eq!(
                rt.state.scene, scene,
                "primary modifier + {letter} left the scene"
            );
        }
        // Once the field gives the keyboard back, the shortcuts work again.
        press(&mut rt, Key::Enter, false);
        press(&mut rt, Key::Command('b'), true);
        assert_ne!(rt.state.scene, scene);
    }
}
