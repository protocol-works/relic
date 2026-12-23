//! The scene catalog hosts build their menus, shortcuts, and command lines from: the six engine
//! scenes followed by every registered [feature scene](crate::feature).

use crate::feature::FeatureId;
use crate::perf::SceneKind;

/// Menu section a scene is listed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SceneGroup {
    /// The hand-built engine scenes (`Sculpture` … `Physics`).
    Engine,
    /// Single-topic scenes from the [feature registry](crate::feature::FEATURES).
    Features,
}

impl SceneGroup {
    /// Both groups, in menu order.
    pub const ALL: [Self; 2] = [Self::Engine, Self::Features];

    /// Section heading.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Engine => "Engine",
            Self::Features => "Features",
        }
    }
}

/// Keyboard shortcut that selects a scene: the first nine scenes are on the number keys, the
/// next ones on letters held with the platform's primary modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SceneShortcut {
    /// A number key, `1`–`9`.
    Digit(u32),
    /// An uppercase letter, held with Command on macOS and Control elsewhere.
    Letter(char),
}

impl SceneShortcut {
    /// Letters for the scenes after the ninth, in menu order. The list skips `H` (hide), `M`
    /// (minimize), `Q` (quit), and `W` (close window) on macOS.
    pub const LETTERS: [char; 22] = [
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'I', 'J', 'K', 'L', 'N', 'O', 'P', 'R', 'S', 'T', 'U',
        'V', 'X', 'Y', 'Z',
    ];

    /// The shortcut of the scene at `position` in [`SceneKind::all`].
    pub fn at(position: usize) -> Option<Self> {
        match position {
            0..9 => u32::try_from(position + 1).ok().map(Self::Digit),
            _ => Self::LETTERS.get(position - 9).copied().map(Self::Letter),
        }
    }

    /// Keycap text: `7`, or `⌘A` with `mac` set and `Ctrl+A` otherwise.
    pub fn label(self, mac: bool) -> String {
        match self {
            Self::Digit(digit) => digit.to_string(),
            Self::Letter(letter) if mac => format!("⌘{letter}"),
            Self::Letter(letter) => format!("Ctrl+{letter}"),
        }
    }
}

impl SceneKind {
    /// The six engine scenes, in shortcut order (`1`–`6`).
    pub const ENGINE: [Self; 6] = [
        Self::Sculpture,
        Self::Materials,
        Self::Tier1Lab,
        Self::Tier2Lab,
        Self::Tier3Studio,
        Self::Tier4Arena,
    ];

    /// Every scene in menu order: the engine scenes, then the feature registry.
    pub fn all() -> impl Iterator<Item = Self> {
        Self::ENGINE
            .into_iter()
            .chain(FeatureId::all().map(Self::Feature))
    }

    /// Menu section this scene belongs to.
    pub const fn group(self) -> SceneGroup {
        match self {
            Self::Feature(_) => SceneGroup::Features,
            _ => SceneGroup::Engine,
        }
    }

    /// Canonical command-line name (`--scene <name>`), accepted by [`Self::parse`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sculpture => "sculpture",
            Self::Materials => "materials",
            Self::Tier1Lab => "raycast",
            Self::Tier2Lab => "postfx",
            Self::Tier3Studio => "studio",
            Self::Tier4Arena => "physics",
            Self::Feature(id) => id.info().id,
        }
    }

    /// The scene on number key `digit`: `1`–`6` are the engine scenes and `7`–`9` the first
    /// three feature scenes.
    pub fn from_digit(digit: u32) -> Option<Self> {
        let index = usize::try_from(digit).ok()?.checked_sub(1)?;
        if digit > 9 {
            return None;
        }
        Self::all().nth(index)
    }

    /// The number key that selects this scene, if it has one.
    pub fn digit(self) -> Option<u32> {
        match self.shortcut()? {
            SceneShortcut::Digit(digit) => Some(digit),
            SceneShortcut::Letter(_) => None,
        }
    }

    /// The keyboard shortcut that selects this scene, if it has one.
    pub fn shortcut(self) -> Option<SceneShortcut> {
        SceneShortcut::at(Self::all().position(|scene| scene == self)?)
    }

    /// The scene on `letter` held with the primary modifier (either case): the tenth scene is
    /// on `A`, the eleventh on `B`, and so on through [`SceneShortcut::LETTERS`].
    pub fn from_letter(letter: char) -> Option<Self> {
        let letter = letter.to_ascii_uppercase();
        let index = SceneShortcut::LETTERS.iter().position(|l| *l == letter)?;
        Self::all().nth(9 + index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scene_round_trips_through_its_name_and_number_key() {
        let scenes: Vec<_> = SceneKind::all().collect();
        assert_eq!(&scenes[..6], &SceneKind::ENGINE);
        assert!(
            scenes.len() > 6,
            "the feature registry is listed after the engine scenes"
        );
        for (i, &scene) in scenes.iter().enumerate() {
            assert_eq!(
                SceneKind::parse(scene.name()),
                Some(scene),
                "{}",
                scene.name()
            );
            assert!(!scene.label().is_empty());
            let expected_group = if i < 6 {
                SceneGroup::Engine
            } else {
                SceneGroup::Features
            };
            assert_eq!(scene.group(), expected_group);
            if let Some(digit) = scene.digit() {
                assert_eq!(digit as usize, i + 1);
                assert_eq!(SceneKind::from_digit(digit), Some(scene));
                assert_eq!(SceneKind::parse(&digit.to_string()), Some(scene));
            } else {
                assert!(i >= 9, "only scenes past the ninth lack a number key");
            }
        }
        assert_eq!(SceneKind::from_digit(0), None);
        assert_eq!(SceneKind::from_digit(10), None);
    }

    #[test]
    fn scenes_past_the_ninth_continue_on_modifier_letters() {
        let scenes: Vec<_> = SceneKind::all().collect();
        assert!(
            scenes.len() > 9,
            "the registry has scenes past the number keys"
        );
        for (i, &scene) in scenes.iter().enumerate().skip(9) {
            if let Some(&letter) = SceneShortcut::LETTERS.get(i - 9) {
                assert_eq!(scene.shortcut(), Some(SceneShortcut::Letter(letter)));
                assert_eq!(SceneKind::from_letter(letter), Some(scene));
                assert_eq!(
                    SceneKind::from_letter(letter.to_ascii_lowercase()),
                    Some(scene)
                );
            } else {
                assert_eq!(scene.shortcut(), None);
            }
        }
        assert_eq!(
            scenes[9].shortcut().map(|s| s.label(true)).as_deref(),
            Some("⌘A")
        );
        assert_eq!(
            scenes[9].shortcut().map(|s| s.label(false)).as_deref(),
            Some("Ctrl+A")
        );
        assert_eq!(
            scenes[6].shortcut().map(|s| s.label(true)).as_deref(),
            Some("7")
        );
        // Once all 9 digits + 22 modifier letters are assigned, additional scenes remain
        // selectable from the scene picker and `--scene <name>` without a keyboard shortcut.
        assert_eq!(SceneShortcut::at(9 + SceneShortcut::LETTERS.len()), None);
        // Letters with no scene behind them, and the ones left to the system.
        for unused in SceneShortcut::LETTERS.iter().skip(scenes.len() - 9) {
            assert_eq!(SceneKind::from_letter(*unused), None);
        }
        assert_eq!(SceneKind::from_letter('H'), None);
        assert_eq!(SceneKind::from_letter('Q'), None);
    }
}
