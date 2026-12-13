//! Thin cut-out surfaces for [`StandardMaterial`]: foliage cards, grass, fences, paper and cloth.

use super::StandardMaterial;

impl StandardMaterial {
    /// Smooths the edges of an alpha cutout ([`Self::alpha_cutoff`]) with multisample coverage.
    ///
    /// A plain cutout keeps or discards each pixel whole, so its edges are jagged and shimmer in
    /// motion. With this on, the renderer sharpens the texture's alpha to one pixel around the
    /// cutoff and turns it into multisample coverage, which the target's resolve averages: the
    /// edge is anti-aliased like a geometric one, with no sorting and with depth still written.
    /// It also keeps a distant cutout from thinning out as its alpha blurs across mip levels.
    ///
    /// It needs a multisampled target and an opaque [`Self::blend_mode`]; anywhere else, and
    /// with [`Self::alpha_cutoff`] at zero, the material draws as it does without it. Shadows
    /// keep the hard cutoff.
    #[inline]
    #[must_use]
    pub const fn with_alpha_to_coverage(mut self, alpha_to_coverage: bool) -> Self {
        self.alpha_to_coverage = alpha_to_coverage;
        self
    }

    /// Whether the cutout edges of this material are drawn with multisample coverage: it is
    /// alpha-masked, opaque, and asked for it with [`Self::with_alpha_to_coverage`].
    #[inline]
    pub fn uses_alpha_to_coverage(&self) -> bool {
        self.alpha_to_coverage && self.is_alpha_masked() && !self.is_transparent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_edges_need_an_opaque_cutout_that_asked_for_them() {
        let leaf = StandardMaterial::default().with_alpha_cutoff(0.5);
        assert!(!leaf.uses_alpha_to_coverage(), "off by default");
        assert!(leaf.with_alpha_to_coverage(true).uses_alpha_to_coverage());
        // Without a cutoff there is no edge to smooth, and a blended surface has no coverage.
        let solid = StandardMaterial::default().with_alpha_to_coverage(true);
        assert!(!solid.uses_alpha_to_coverage());
        let blended = leaf.with_alpha_to_coverage(true).transparent(0.5);
        assert!(!blended.uses_alpha_to_coverage());
    }
}
