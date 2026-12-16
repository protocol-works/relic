//! Thin cut-out surfaces for [`StandardMaterial`]: foliage cards, grass, fences, paper and cloth.

use super::StandardMaterial;
use crate::color::{hex_rgb, srgb_to_linear};

/// Default mip-level alpha boost factor (`0.25`) used by coverage-preserving cutouts
/// ([`StandardMaterial::with_cutout_mip_coverage`] and [`StandardMaterial::with_alpha_to_coverage`]).
pub const DEFAULT_ALPHA_MIP_SCALE: f32 = 0.25;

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
    /// with [`Self::alpha_cutoff`] at zero, the material draws as it does without it. Shadows,
    /// skinned meshes and vertex-animated meshes keep the hard cutoff.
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

    /// Sets the screen-space mip-level alpha boost factor (`0.0..=2.0`; non-finite or negative
    /// values clamp to `0.0`) used to preserve silhouette density of `AlphaMode::Mask` cutouts
    /// (`alpha * (1.0 + scale * mip)`) at distance and grazing angles across `1×` and MSAA passes.
    #[inline]
    #[must_use]
    pub const fn with_alpha_mip_scale(mut self, scale: f32) -> Self {
        self.alpha_mip_scale = if scale >= 0.0 {
            if scale <= 2.0 { scale } else { 2.0 }
        } else {
            0.0
        };
        self
    }

    /// Enables or disables screen-space derivative mip-coverage preservation on an alpha-masked
    /// cutout using [`DEFAULT_ALPHA_MIP_SCALE`] (`0.25` when `enabled`, `0.0` when disabled).
    #[inline]
    #[must_use]
    pub const fn with_cutout_mip_coverage(mut self, enabled: bool) -> Self {
        self.alpha_mip_scale = if enabled {
            DEFAULT_ALPHA_MIP_SCALE
        } else {
            0.0
        };
        self
    }

    /// Effective mip-level alpha boost factor (`0.0..=2.0`) for this material's cutout test:
    /// `0.0` when [`Self::is_alpha_masked`] is `false`, [`Self::alpha_mip_scale`] when explicitly
    /// set (`> 0.0`), or [`DEFAULT_ALPHA_MIP_SCALE`] when [`Self::alpha_to_coverage`] is enabled.
    #[inline]
    pub fn effective_alpha_mip_scale(&self) -> f32 {
        if !self.is_alpha_masked() {
            return 0.0;
        }
        let explicit = if self.alpha_mip_scale.is_finite() {
            self.alpha_mip_scale.clamp(0.0, 2.0)
        } else {
            0.0
        };
        if explicit > 0.0 {
            explicit
        } else if self.alpha_to_coverage {
            DEFAULT_ALPHA_MIP_SCALE
        } else {
            0.0
        }
    }

    /// Lets `amount` (`0.0..=1.0`) of the diffuse light through a thin surface, tinted by the
    /// sRGB `0xRRGGBB` `color_hex_srgb`: a leaf, a blade of grass, paper or cloth that glows when
    /// lit from behind.
    ///
    /// Light reaching the side that faces away from the viewer is scattered through the surface
    /// as diffuse light, multiplied by the base color and this tint, and the surface reflects
    /// that much less of it, as in glTF's `KHR_materials_diffuse_transmission`. Directional,
    /// point and spot lights and ambient light all cross it; a shadow cast on either side
    /// darkens it, but the surface does not shadow itself, so the effect is meant for
    /// single-walled geometry (pair it with [`Self::with_double_sided`]). A closed, thick mesh
    /// shadows its own far side and shows little of it.
    ///
    /// A material is thin and translucent or refractive, not both: [`Self::transmission`]
    /// takes precedence and turns this off. Rectangular area lights are not transmitted.
    #[inline]
    #[must_use]
    pub fn with_translucency(self, amount: f32, color_hex_srgb: u32) -> Self {
        self.with_translucency_linear(amount, srgb_to_linear(hex_rgb(color_hex_srgb)))
    }

    /// [`Self::with_translucency`] without changing [`Self::translucency_color`] (white by
    /// default).
    #[inline]
    #[must_use]
    pub const fn with_translucency_amount(mut self, amount: f32) -> Self {
        self.translucency = amount.clamp(0.0, 1.0);
        self
    }

    /// [`Self::with_translucency`] from an already-linear RGB tint.
    #[inline]
    #[must_use]
    pub const fn with_translucency_linear(mut self, amount: f32, color_linear: [f32; 3]) -> Self {
        self.translucency = amount.clamp(0.0, 1.0);
        self.translucency_color = [
            color_linear[0].clamp(0.0, 1.0),
            color_linear[1].clamp(0.0, 1.0),
            color_linear[2].clamp(0.0, 1.0),
        ];
        self
    }

    /// Whether light crosses this material as a thin translucent surface: it has
    /// [`Self::translucency`] and no refractive [`Self::transmission`].
    #[inline]
    pub fn is_translucent(&self) -> bool {
        self.translucency > 1e-4 && !self.is_transmissive()
    }

    /// Share of the diffuse light that crosses the surface per **linear** RGB channel:
    /// [`Self::translucency`] times [`Self::translucency_color`], or zero when the material is
    /// not [`Self::is_translucent`].
    #[inline]
    pub fn translucency_through(&self) -> [f32; 3] {
        if !self.is_translucent() {
            return [0.0; 3];
        }
        let amount = self.translucency.clamp(0.0, 1.0);
        self.translucency_color
            .map(|channel| channel.clamp(0.0, 1.0) * amount)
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

    #[test]
    fn translucency_is_off_by_default_and_yields_to_refraction() {
        let leaf = StandardMaterial::default();
        assert!(!leaf.is_translucent());
        assert_eq!(leaf.translucency_through(), [0.0; 3]);

        let lit = leaf.with_translucency_linear(0.5, [1.0, 0.5, 2.0]);
        assert!(lit.is_translucent());
        // The tint is clamped to what a surface can pass on.
        assert_eq!(lit.translucency_through(), [0.5, 0.25, 0.5]);
        assert_eq!(leaf.with_translucency(1.5, 0xffffff).translucency, 1.0);

        // A refractive volume already says where its light goes.
        let glass = lit.with_transmission(0.9, 1.5);
        assert!(!glass.is_translucent());
        assert_eq!(glass.translucency_through(), [0.0; 3]);
    }

    #[test]
    fn cutout_mip_scale_requires_alpha_mask_and_clamps_cleanly() {
        let opaque = StandardMaterial::default().with_cutout_mip_coverage(true);
        assert_eq!(
            opaque.effective_alpha_mip_scale(),
            0.0,
            "inactive without alpha_cutoff"
        );

        let masked = StandardMaterial::default().with_alpha_cutoff(0.5);
        assert_eq!(masked.effective_alpha_mip_scale(), 0.0);
        assert_eq!(
            masked
                .with_cutout_mip_coverage(true)
                .effective_alpha_mip_scale(),
            DEFAULT_ALPHA_MIP_SCALE
        );
        assert_eq!(
            masked
                .with_alpha_to_coverage(true)
                .effective_alpha_mip_scale(),
            DEFAULT_ALPHA_MIP_SCALE
        );
        assert_eq!(
            masked
                .with_alpha_to_coverage(true)
                .with_alpha_mip_scale(0.6)
                .effective_alpha_mip_scale(),
            0.6
        );
        assert_eq!(
            masked.with_alpha_mip_scale(5.0).effective_alpha_mip_scale(),
            2.0
        );
        assert_eq!(
            masked
                .with_alpha_mip_scale(f32::NAN)
                .effective_alpha_mip_scale(),
            0.0
        );
    }
}
