//! Scene shortcuts, resolved through the shared scene catalog: number keys for the first nine
//! scenes, then the primary modifier (Command on macOS, Control elsewhere) with a letter.

use relic_example_scenes::{SceneKind, SceneShortcut};
use winit::keyboard::{KeyCode, ModifiersState};

const DIGITS: [KeyCode; 9] = [
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
    KeyCode::Digit8,
    KeyCode::Digit9,
];

/// Key codes for [`SceneShortcut::LETTERS`], in the same order.
const LETTERS: [KeyCode; SceneShortcut::LETTERS.len()] = [
    KeyCode::KeyA,
    KeyCode::KeyB,
    KeyCode::KeyC,
    KeyCode::KeyD,
    KeyCode::KeyE,
    KeyCode::KeyF,
    KeyCode::KeyG,
    KeyCode::KeyI,
    KeyCode::KeyJ,
    KeyCode::KeyK,
    KeyCode::KeyL,
    KeyCode::KeyN,
    KeyCode::KeyO,
    KeyCode::KeyP,
    KeyCode::KeyR,
    KeyCode::KeyS,
    KeyCode::KeyT,
    KeyCode::KeyU,
    KeyCode::KeyV,
    KeyCode::KeyX,
    KeyCode::KeyY,
    KeyCode::KeyZ,
];

/// Whether the platform's primary shortcut modifier is held.
fn primary(modifiers: ModifiersState) -> bool {
    if cfg!(target_os = "macos") {
        modifiers.super_key()
    } else {
        modifiers.control_key()
    }
}

/// The scene `code` selects with `modifiers` held, per the shared scene catalog.
pub(crate) fn shortcut_scene(code: KeyCode, modifiers: ModifiersState) -> Option<SceneKind> {
    if primary(modifiers) {
        let index = LETTERS.iter().position(|letter| *letter == code)?;
        SceneKind::from_letter(SceneShortcut::LETTERS[index])
    } else {
        let index = DIGITS.iter().position(|digit| *digit == code)?;
        SceneKind::from_digit(index as u32 + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held() -> ModifiersState {
        if cfg!(target_os = "macos") {
            ModifiersState::SUPER
        } else {
            ModifiersState::CONTROL
        }
    }

    #[test]
    fn number_keys_follow_the_catalog_order() {
        let none = ModifiersState::empty();
        let scene = |code| shortcut_scene(code, none);
        assert_eq!(scene(KeyCode::Digit1), Some(SceneKind::Sculpture));
        assert_eq!(scene(KeyCode::Digit6), Some(SceneKind::Tier4Arena));
        assert_eq!(scene(KeyCode::Digit7), SceneKind::from_digit(7));
        assert!(matches!(
            scene(KeyCode::Digit7),
            Some(SceneKind::Feature(_))
        ));
        assert_eq!(scene(KeyCode::Digit0), None);
        assert_eq!(
            scene(KeyCode::KeyA),
            None,
            "a bare letter is not a scene key"
        );
    }

    #[test]
    fn the_primary_modifier_with_a_letter_continues_after_the_ninth_scene() {
        let tenth = SceneKind::all().nth(9);
        assert!(tenth.is_some(), "the catalog has a tenth scene");
        assert_eq!(shortcut_scene(KeyCode::KeyA, held()), tenth);
        assert_eq!(
            shortcut_scene(KeyCode::KeyB, held()),
            SceneKind::all().nth(10)
        );
        assert_eq!(shortcut_scene(KeyCode::KeyH, held()), None);
        // Shift alone is not the primary modifier.
        assert_eq!(shortcut_scene(KeyCode::KeyA, ModifiersState::SHIFT), None);
    }
}
