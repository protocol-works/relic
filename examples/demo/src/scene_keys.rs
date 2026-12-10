//! Number-key scene shortcuts, resolved through the shared scene catalog.

use relic_example_scenes::SceneKind;
use winit::keyboard::KeyCode;

/// The scene on number key `code` (`Digit1`–`Digit9`), per the shared scene catalog.
pub(crate) fn digit_scene(code: KeyCode) -> Option<SceneKind> {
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
    let index = DIGITS.iter().position(|digit| *digit == code)?;
    SceneKind::from_digit(index as u32 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_keys_follow_the_catalog_order() {
        assert_eq!(digit_scene(KeyCode::Digit1), Some(SceneKind::Sculpture));
        assert_eq!(digit_scene(KeyCode::Digit6), Some(SceneKind::Tier4Arena));
        assert_eq!(digit_scene(KeyCode::Digit7), SceneKind::from_digit(7));
        assert!(matches!(
            digit_scene(KeyCode::Digit7),
            Some(SceneKind::Feature(_))
        ));
        assert_eq!(digit_scene(KeyCode::Digit0), None);
        assert_eq!(digit_scene(KeyCode::KeyA), None);
    }
}
