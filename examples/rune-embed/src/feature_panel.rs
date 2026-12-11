//! Right-hand panel for a feature scene, generated from its
//! [`FeatureInfo`](relic_example_scenes::FeatureInfo) and the controls it
//! declares: title, explanation, readouts, then one widget per [`Control`].

use relic_example_scenes::{Control, ControlInput, ControlKind, FeatureId};
use relic_rune::prelude::*;

use super::{
    AppState, font_style, glass_shadow, occlude_3d, postfx_toggle_row, seg_pill, slider_widget,
    stat_chip, ui_color,
};

const TRACK_W: f32 = 264.0;
/// Choice options per row before the pills wrap onto another row.
const CHOICE_COLUMNS: usize = 3;

/// Element key of `control` in the panel of `id` (`feature-<scene>-<control>`).
pub(crate) fn control_key(id: FeatureId, control: &str) -> String {
    format!("feature-{}-{control}", id.info().id)
}

impl AppState {
    /// Routes a panel interaction to feature scene `id`.
    pub(crate) fn apply_feature(
        &mut self,
        id: FeatureId,
        control: &'static str,
        input: ControlInput,
    ) {
        self.features.get_mut(id).apply(control, input);
        self.refresh_cpu_render_stats();
    }
}

fn control_label(label: &str) -> El {
    text(label)
        .font(font_style(10.5, 580.0))
        .color(ui_color(0xedf0f5, 0.94))
}

fn control_widget(id: FeatureId, control: &Control) -> El {
    let key = control_key(id, control.id);
    let name = control.id;
    match control.kind {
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
            for (row_index, chunk) in options.chunks(CHOICE_COLUMNS).enumerate() {
                let mut pills = row().w_full().gap(4.0);
                for (column, option) in chunk.iter().enumerate() {
                    let index = row_index * CHOICE_COLUMNS + column;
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
            group
        }
        ControlKind::Action => row()
            .key(key)
            .role("button")
            .label(control.label)
            .w_full()
            .py(5.5)
            .center()
            .radius(8.0)
            .fill(ui_color(0xffffff, 0.05))
            .border(1.0, ui_color(0xffffff, 0.10))
            .hover_fill(ui_color(0xffffff, 0.10))
            .cursor(Cursor::Pointer)
            .on_press(move |s: &mut AppState| s.apply_feature(id, name, ControlInput::Action))
            .child(control_label(control.label)),
    }
}

/// Floating obsidian-glass panel for feature scene `id`.
pub(crate) fn build_feature_card(s: &AppState, id: FeatureId) -> El {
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
        let mut chips = row().w_full().gap(5.0);
        for readout in readouts {
            let key = format!("feature-readout-{}", readout.label.to_ascii_lowercase());
            chips = chips.child(stat_chip(&key, readout.label, readout.value));
        }
        card = card.child(chips);
    }

    let controls = scene.controls();
    if !controls.is_empty() {
        card = card.child(el().w_full().h(1.0).fill(subtle_border));
    }
    for control in &controls {
        card = card.child(control_widget(id, control));
    }
    occlude_3d(card)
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
        click(&mut rt, &menu_key(scene));
        assert_eq!(rt.state.scene, scene);
        assert!(rt.find("feature-card").is_some());
        assert!(rt.find("feature-summary").is_some());

        click(&mut rt, &menu_key(SceneKind::Materials));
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
            click(&mut rt, &menu_key(SceneKind::Feature(id)));
            for control in rt.state.features.get(id).controls() {
                let key = control_key(id, control.id);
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
                }
            }
        }
    }

    #[test]
    fn the_panel_shows_every_readout_and_its_reset_button_reaches_the_scene() {
        let mut rt = runtime();
        let id = FeatureId::parse("primitives").expect("primitives is registered");
        click(&mut rt, &menu_key(SceneKind::Feature(id)));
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
        click(&mut rt, &menu_key(SceneKind::Feature(id)));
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
        click(&mut rt, &menu_key(SceneKind::Feature(id)));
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
}
