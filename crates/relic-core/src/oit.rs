//! Order-independent transparency configuration ([`OitMode`]) for [`crate::Scene`].

use crate::world::Scene;

/// Transparency compositing mode for translucent surfaces in a [`Scene`] or `Renderer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OitMode {
    /// Traditional back-to-front depth-sorted alpha blending (default).
    #[default]
    Sorted,
    /// McGuire & Bavoil (2013) Weighted Blended Order-Independent Transparency (WBOIT).
    ///
    /// Accumulates translucent surfaces into offscreen MRT targets (`Rgba16Float` weighted
    /// premultiplied radiance + `R8Unorm` multiplicative revealage) with `LessEqual` depth
    /// testing and `depth_write: false`, then composites over the opaque scene in a single
    /// fullscreen resolve pass — eliminating draw-order sensitivity and intersecting-surface
    /// sorting pops.
    WeightedBlended,
}

impl OitMode {
    /// Returns `true` when [`Self::WeightedBlended`] order-independent transparency is selected.
    #[inline]
    #[must_use]
    pub const fn is_weighted_blended(self) -> bool {
        matches!(self, Self::WeightedBlended)
    }
}

impl Scene {
    /// Sets the scene's transparency compositing mode ([`OitMode`]) in builder style.
    #[inline]
    #[must_use]
    pub const fn with_oit_mode(mut self, mode: OitMode) -> Self {
        self.oit_mode = mode;
        self
    }

    /// Updates the scene's transparency compositing mode ([`OitMode`]).
    #[inline]
    pub fn set_oit_mode(&mut self, mode: OitMode) -> &mut Self {
        self.oit_mode = mode;
        self
    }

    /// Active transparency compositing mode ([`OitMode`]) configured on this scene.
    #[inline]
    #[must_use]
    pub const fn oit_mode(&self) -> OitMode {
        self.oit_mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oit_mode_defaults_to_sorted_and_roundtrips_on_scene() {
        assert_eq!(OitMode::default(), OitMode::Sorted);
        assert!(!OitMode::Sorted.is_weighted_blended());
        assert!(OitMode::WeightedBlended.is_weighted_blended());

        let mut scene = Scene::new();
        assert_eq!(scene.oit_mode(), OitMode::Sorted);
        scene.set_oit_mode(OitMode::WeightedBlended);
        assert_eq!(scene.oit_mode(), OitMode::WeightedBlended);

        let scene = Scene::new().with_oit_mode(OitMode::WeightedBlended);
        assert_eq!(scene.oit_mode(), OitMode::WeightedBlended);
    }
}
