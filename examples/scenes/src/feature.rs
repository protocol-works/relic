//! Feature scene registry: small single-topic scenes that hosts list, run, and build a control
//! panel for without knowing them individually.
//!
//! A feature scene is one module implementing [`FeatureScene`] plus one [`FeatureEntry`] line in
//! [`FEATURES`]. It describes itself with a [`FeatureInfo`] (menu title, a short explanation, and
//! its camera framing) and declares its controls as data ([`Control`]), so a host can render a
//! panel and route input back through [`FeatureScene::apply`] with no per-scene UI code.

mod primitives;

use relic_core::Scene;

use crate::perf::CameraPreset;

pub use primitives::Primitives;

/// Static description of a feature scene, shown in menus and the info panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureInfo {
    /// Kebab-case name used on the command line (`--scene <id>`).
    pub id: &'static str,
    /// Short menu label.
    pub title: &'static str,
    /// Two or three sentences on what the scene demonstrates.
    pub summary: &'static str,
    /// Background clear color as `0xRRGGBB` sRGB hex.
    pub background_hex: u32,
    /// Full-bleed home camera (see [`CameraPreset::beside_hud`] for the framing next to panels).
    pub home: CameraPreset,
}

/// One registered feature scene: its description and how to build it.
#[derive(Clone, Copy, Debug)]
pub struct FeatureEntry {
    /// Menu and framing metadata.
    pub info: FeatureInfo,
    /// Builds the scene in its initial state.
    pub build: fn() -> Box<dyn FeatureScene>,
}

/// Every feature scene, in menu order. Add a scene by appending its entry here.
pub const FEATURES: &[FeatureEntry] = &[FeatureEntry {
    info: Primitives::INFO,
    build: || Box::new(Primitives::new()),
}];

/// Index of a feature scene in [`FEATURES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeatureId(u8);

impl FeatureId {
    /// The id for position `index` in [`FEATURES`], or `None` past its end.
    pub const fn new(index: usize) -> Option<Self> {
        if index < FEATURES.len() && index <= u8::MAX as usize {
            Some(Self(index as u8))
        } else {
            None
        }
    }

    /// Position in [`FEATURES`].
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The scene's static description.
    pub const fn info(self) -> &'static FeatureInfo {
        &FEATURES[self.0 as usize].info
    }

    /// Every registered id, in menu order.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..FEATURES.len()).filter_map(Self::new)
    }

    /// Looks a scene up by its [`FeatureInfo::id`] (case-insensitive).
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim();
        Self::all().find(|id| id.info().id.eq_ignore_ascii_case(name))
    }
}

/// What kind of input a [`Control`] takes, with its current value.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlKind {
    /// A continuous value in `min..=max`.
    Slider {
        /// Current value.
        value: f32,
        /// Lowest value.
        min: f32,
        /// Highest value.
        max: f32,
    },
    /// An on / off switch.
    Toggle {
        /// Whether it is on.
        on: bool,
    },
    /// One of a few named options.
    Choice {
        /// Option labels.
        options: &'static [&'static str],
        /// Index of the selected option.
        selected: usize,
    },
    /// A momentary button.
    Action,
}

/// One control a feature scene exposes, declared as data for the host to render.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    /// Stable name passed back to [`FeatureScene::apply`] (kebab-case, unique per scene).
    pub id: &'static str,
    /// Display label.
    pub label: &'static str,
    /// One short line saying what the control does (may be empty). `rune-embed` shows it under
    /// toggles only; sliders, choices and actions are drawn without it.
    pub hint: &'static str,
    /// Input kind and current value.
    pub kind: ControlKind,
}

impl Control {
    /// A slider at `value` within `min..=max`.
    pub const fn slider(
        id: &'static str,
        label: &'static str,
        value: f32,
        min: f32,
        max: f32,
    ) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Slider { value, min, max },
        }
    }

    /// An on / off switch.
    pub const fn toggle(id: &'static str, label: &'static str, on: bool) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Toggle { on },
        }
    }

    /// A choice between `options`, with `selected` active.
    pub const fn choice(
        id: &'static str,
        label: &'static str,
        options: &'static [&'static str],
        selected: usize,
    ) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Choice { options, selected },
        }
    }

    /// Adds a one-line explanation. `rune-embed` shows it under toggles only.
    #[must_use]
    pub const fn with_hint(mut self, hint: &'static str) -> Self {
        self.hint = hint;
        self
    }

    /// A momentary button.
    pub const fn action(id: &'static str, label: &'static str) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Action,
        }
    }
}

/// A new value for a [`Control`], sent by the host when the user operates it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlInput {
    /// A slider moved to this value (hosts send values inside the declared range).
    Slider(f32),
    /// A toggle was set on or off.
    Toggle(bool),
    /// A choice selected the option at this index.
    Choice(usize),
    /// An action button was pressed.
    Action,
}

/// A labeled figure a feature scene reports next to its controls (triangle counts, file sizes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Readout {
    /// What the figure is.
    pub label: &'static str,
    /// The figure, already formatted.
    pub value: String,
}

impl Readout {
    /// A readout of `value` under `label`.
    pub fn new(label: &'static str, value: impl Into<String>) -> Self {
        Self {
            label,
            value: value.into(),
        }
    }
}

/// A single-topic showcase scene a host can run generically.
///
/// Implementations are GPU- and UI-free and deterministic: all motion comes from the `dt` passed
/// to [`Self::step`].
pub trait FeatureScene {
    /// The scene to render.
    fn scene(&self) -> &Scene;

    /// Advances animation by `dt` seconds. Called only while the scene is shown.
    fn step(&mut self, dt: f32) {
        let _ = dt;
    }

    /// Whether the scene is still moving. Hosts stop redrawing once this is `false` and the
    /// camera has settled, so return `true` only while something visibly changes.
    fn is_animating(&self) -> bool {
        false
    }

    /// The scene's controls with their current values, in display order.
    fn controls(&self) -> Vec<Control> {
        Vec::new()
    }

    /// Applies `input` to the control named `control`. Unknown names, mismatched input kinds,
    /// non-finite slider values and choice indices past the last option are ignored; slider
    /// values outside the declared range are clamped to it.
    fn apply(&mut self, control: &str, input: ControlInput) {
        let _ = (control, input);
    }

    /// Figures to show next to the controls.
    fn readouts(&self) -> Vec<Readout> {
        Vec::new()
    }
}

/// Every registered feature scene, built once and indexed by [`FeatureId`].
pub struct FeatureDeck {
    scenes: Vec<Box<dyn FeatureScene>>,
}

impl Default for FeatureDeck {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for FeatureDeck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeatureDeck")
            .field("scenes", &self.scenes.len())
            .finish()
    }
}

impl FeatureDeck {
    /// Builds every scene in [`FEATURES`].
    pub fn new() -> Self {
        Self {
            scenes: FEATURES.iter().map(|entry| (entry.build)()).collect(),
        }
    }

    /// The scene registered under `id`.
    pub fn get(&self, id: FeatureId) -> &dyn FeatureScene {
        self.scenes[id.index()].as_ref()
    }

    /// The scene registered under `id`, mutably.
    pub fn get_mut(&mut self, id: FeatureId) -> &mut dyn FeatureScene {
        self.scenes[id.index()].as_mut()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn registry_ids_are_unique_kebab_case_and_round_trip_through_parse() {
        let mut seen = HashSet::new();
        for id in FeatureId::all() {
            let info = id.info();
            assert!(seen.insert(info.id), "duplicate feature id {}", info.id);
            assert!(
                !info.id.is_empty()
                    && info
                        .id
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
                "{} is not kebab-case",
                info.id
            );
            assert!(!info.title.is_empty() && !info.summary.is_empty());
            assert_eq!(FeatureId::parse(info.id), Some(id));
            assert_eq!(FeatureId::parse(&info.id.to_ascii_uppercase()), Some(id));
        }
        assert_eq!(seen.len(), FEATURES.len());
        assert_eq!(FeatureId::new(FEATURES.len()), None);
        assert_eq!(FeatureId::parse("no-such-scene"), None);
    }

    #[test]
    fn every_scene_builds_and_declares_unique_controls_that_report_their_value() {
        let mut deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let title = id.info().title;
            let controls = deck.get(id).controls();
            let names: HashSet<_> = controls.iter().map(|c| c.id).collect();
            assert_eq!(names.len(), controls.len(), "{title}: duplicate control id");

            for control in &controls {
                let input = match control.kind {
                    ControlKind::Slider { min, max, .. } => ControlInput::Slider((min + max) * 0.5),
                    ControlKind::Toggle { on } => ControlInput::Toggle(!on),
                    ControlKind::Choice { options, selected } => {
                        ControlInput::Choice((selected + 1) % options.len())
                    }
                    ControlKind::Action => ControlInput::Action,
                };
                deck.get_mut(id).apply(control.id, input);
                let after = deck.get(id).controls();
                let now = after
                    .iter()
                    .find(|c| c.id == control.id)
                    .unwrap_or_else(|| panic!("{title}: control {} vanished", control.id));
                match (&now.kind, input) {
                    (ControlKind::Slider { value, .. }, ControlInput::Slider(sent)) => {
                        assert!(
                            (value - sent).abs() < 1e-4,
                            "{title}: {} ignored",
                            control.id
                        );
                    }
                    (ControlKind::Toggle { on }, ControlInput::Toggle(sent)) => {
                        assert_eq!(*on, sent, "{title}: {} ignored", control.id);
                    }
                    (ControlKind::Choice { selected, .. }, ControlInput::Choice(sent)) => {
                        assert_eq!(*selected, sent, "{title}: {} ignored", control.id);
                    }
                    (ControlKind::Action, ControlInput::Action) => {}
                    (kind, _) => panic!("{title}: {} changed kind to {kind:?}", control.id),
                }
            }
        }
    }

    /// A host draws controls straight from the declaration, so a scene must not declare one the
    /// host cannot draw: an empty or inverted slider range, a value outside it, a choice with no
    /// options.
    #[test]
    fn every_declared_control_is_well_formed() {
        let deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let title = id.info().title;
            for control in deck.get(id).controls() {
                let name = control.id;
                assert!(!name.is_empty() && !control.label.is_empty(), "{title}");
                match control.kind {
                    ControlKind::Slider { value, min, max } => {
                        assert!(
                            value.is_finite() && min.is_finite() && max.is_finite(),
                            "{title}: {name} has a non-finite value or range"
                        );
                        assert!(min < max, "{title}: {name} has an empty or inverted range");
                        assert!(
                            (min..=max).contains(&value),
                            "{title}: {name} starts at {value}, outside {min}..={max}"
                        );
                    }
                    ControlKind::Choice { options, selected } => {
                        assert!(!options.is_empty(), "{title}: {name} has no options");
                        assert!(
                            selected < options.len(),
                            "{title}: {name} selects option {selected} of {}",
                            options.len()
                        );
                    }
                    ControlKind::Toggle { .. } | ControlKind::Action => {}
                }
            }
        }
    }

    /// The `apply` contract for input a host did not sanitize: sliders clamp to their declared
    /// range, and non-finite values and choices past the last option change nothing.
    #[test]
    fn out_of_range_and_non_finite_inputs_never_leave_the_declared_range() {
        let mut deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let title = id.info().title;
            for control in deck.get(id).controls() {
                let name = control.id;
                match control.kind {
                    ControlKind::Slider { min, max, .. } => {
                        for (sent, expected) in [(min - 1.0, min), (max + 1.0, max)] {
                            deck.get_mut(id).apply(name, ControlInput::Slider(sent));
                            assert_eq!(
                                slider_value(&deck, id, name),
                                expected,
                                "{title}: {name} did not clamp {sent}"
                            );
                        }
                        for sent in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                            deck.get_mut(id).apply(name, ControlInput::Slider(sent));
                            assert_eq!(
                                slider_value(&deck, id, name),
                                max,
                                "{title}: {name} accepted {sent}"
                            );
                        }
                    }
                    ControlKind::Choice { options, .. } => {
                        let before = deck.get(id).controls();
                        deck.get_mut(id)
                            .apply(name, ControlInput::Choice(options.len()));
                        deck.get_mut(id)
                            .apply(name, ControlInput::Choice(usize::MAX));
                        assert_eq!(deck.get(id).controls(), before, "{title}: {name}");
                    }
                    ControlKind::Toggle { .. } | ControlKind::Action => {}
                }
            }
        }
    }

    fn slider_value(deck: &FeatureDeck, id: FeatureId, name: &str) -> f32 {
        deck.get(id)
            .controls()
            .into_iter()
            .find_map(|c| match c.kind {
                ControlKind::Slider { value, .. } if c.id == name => Some(value),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no slider {name}"))
    }

    #[test]
    fn unknown_controls_and_mismatched_inputs_leave_a_scene_unchanged() {
        let mut deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let before = deck.get(id).controls();
            deck.get_mut(id)
                .apply("no-such-control", ControlInput::Action);
            for control in &before {
                let wrong = match control.kind {
                    ControlKind::Slider { .. } => ControlInput::Choice(0),
                    _ => ControlInput::Slider(0.5),
                };
                deck.get_mut(id).apply(control.id, wrong);
            }
            assert_eq!(deck.get(id).controls(), before, "{}", id.info().title);
        }
    }
}
