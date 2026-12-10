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
        let position = Self::all().position(|scene| scene == self)?;
        u32::try_from(position + 1).ok().filter(|digit| *digit <= 9)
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
}
