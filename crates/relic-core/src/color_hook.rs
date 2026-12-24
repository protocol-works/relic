//! Values that a scene hands to the renderer's colour hook: [`ColorHookValues`].

/// Up to [`Self::MAX`] `vec4`s that the renderer's colour hook reads while it draws this scene.
///
/// They do nothing by themselves: a hook has to be installed on the renderer, and the scene has to
/// carry values ([`crate::Scene::color_hook`]). What each number means is up to the hook.
///
/// Equality compares bits, so a NaN does not keep a picture from settling.
#[derive(Clone, Copy, Debug)]
pub struct ColorHookValues {
    values: [[f32; 4]; Self::MAX],
    len: u8,
}

impl ColorHookValues {
    /// Most values a scene hands to the hook.
    pub const MAX: usize = 32;

    /// For a hook that needs no values.
    pub const EMPTY: Self = Self::new([]);

    /// Values for the hook. Entries past `N` read as zero in WGSL. More than [`Self::MAX`] do not
    /// compile.
    ///
    /// ```
    /// use relic_core::ColorHookValues;
    ///
    /// let values = ColorHookValues::new([[1.0, 0.5, 0.25, 0.0], [0.0; 4]]);
    /// assert_eq!(values.as_slice().len(), 2);
    /// ```
    ///
    /// ```compile_fail
    /// let too_many = relic_core::ColorHookValues::new([[0.0; 4]; 33]);
    /// ```
    pub const fn new<const N: usize>(values: [[f32; 4]; N]) -> Self {
        const { assert!(N <= Self::MAX, "a colour hook reads at most 32 values") }
        let mut all = [[0.0; 4]; Self::MAX];
        let mut i = 0;
        while i < N {
            all[i] = values[i];
            i += 1;
        }
        Self {
            values: all,
            len: N as u8,
        }
    }

    /// The values that were given, without the zeroes that fill the rest.
    pub fn as_slice(&self) -> &[[f32; 4]] {
        &self.values[..usize::from(self.len)]
    }
}

impl PartialEq for ColorHookValues {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self
                .as_slice()
                .iter()
                .flatten()
                .zip(other.as_slice().iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for ColorHookValues {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scene;

    #[test]
    fn equality_compares_bits_and_the_number_of_values() {
        let nan = ColorHookValues::new([[f32::NAN, 1.0, 2.0, 3.0]]);
        assert_eq!(nan, nan);
        assert_ne!(
            ColorHookValues::new([[0.0; 4]]),
            ColorHookValues::new([[-0.0, 0.0, 0.0, 0.0]])
        );
        assert_ne!(ColorHookValues::EMPTY, ColorHookValues::new([[0.0; 4]]));
        assert!(ColorHookValues::EMPTY.as_slice().is_empty());
        let full = ColorHookValues::new([[7.0; 4]; ColorHookValues::MAX]);
        assert_eq!(full.as_slice(), [[7.0; 4]; ColorHookValues::MAX]);
    }

    #[test]
    fn a_scene_has_no_values_and_no_clear_color_until_they_are_set() {
        let values = ColorHookValues::new([[1.0; 4]]);
        let mut scene = Scene::new();
        assert_eq!((scene.color_hook, scene.clear_color), (None, None));
        scene
            .set_color_hook_values(Some(values))
            .set_clear_color(Some([0.1, 0.2, 0.3]));
        assert_eq!(scene.color_hook, Some(values));
        assert_eq!(scene.clear_color, Some([0.1, 0.2, 0.3]));
        scene.set_color_hook_values(None).set_clear_color(None);
        assert_eq!((scene.color_hook, scene.clear_color), (None, None));
        assert_eq!(
            Scene::new().with_color_hook_values(values).color_hook,
            Some(values)
        );
    }
}
