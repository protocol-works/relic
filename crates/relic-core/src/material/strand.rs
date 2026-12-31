//! Opt-in dual-lobe anisotropic strand & Charlie microfiber velvet shading ([`StrandParams`]) for
//! [`StandardMaterial`].
//!
//! Combines Kajiya–Kay / Marschner tangent-shifted primary and tinted secondary specular lobes
//! with grazing Charlie microfiber velvet retro-reflection, gated behind the `pbr-strand` cargo
//! feature so default / slim `wasm32` builds pay zero overhead.

use super::StandardMaterial;
use crate::color::{hex_rgb, srgb_to_linear};

/// Dual-lobe anisotropic strand (Kajiya–Kay / Marschner) and grazing Charlie microfiber velvet
/// parameters attached to a [`StandardMaterial`] via [`StandardMaterial::with_strand`].
///
/// The primary lobe shifts the strand tangent along the surface normal by [`Self::primary_shift`]
/// (modeling hair cuticle tilt or silk weave ridges), while the secondary lobe shifts by
/// [`Self::secondary_shift`] and carries a linear RGB [`Self::secondary_tint`] (modeling internal
/// TRT scattering or dyed silk/microfiber under-sheen). Setting [`Self::velvet_fuzz`] above `0.0`
/// adds grazing Charlie microfiber retro-reflection for plush theater velvet and brushed fabrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrandParams {
    /// Primary specular lobe tangent shift along the surface normal in `-1.0..=1.0`
    /// (default `-0.12`).
    pub primary_shift: f32,
    /// Primary lobe specular sharpness / glossiness in `0.0..=1.0` (mapped to Kajiya–Kay exponent
    /// `8..=512`, default `0.72`).
    pub primary_gloss: f32,
    /// Primary specular lobe intensity multiplier in `0.0..=2.0` (default `0.90`).
    pub primary_strength: f32,
    /// Secondary (colored / TRT) specular lobe tangent shift in `-1.0..=1.0` (default `+0.22`).
    pub secondary_shift: f32,
    /// Secondary lobe specular sharpness / glossiness in `0.0..=1.0` (default `0.42`).
    pub secondary_gloss: f32,
    /// **Linear** RGB tint of the secondary specular lobe (default `[1.0, 0.85, 0.72]`).
    pub secondary_tint: [f32; 3],
    /// Secondary specular lobe intensity multiplier in `0.0..=2.0` (default `0.65`).
    pub secondary_strength: f32,
    /// Grazing microfiber velvet fuzz / Charlie retro-reflection intensity in `0.0..=2.0`
    /// (`0.0` = pure hair/silk, `0.8..=1.5` = plush theater velvet; default `0.0`).
    pub velvet_fuzz: f32,
    /// Counter-clockwise rotation in radians of the strand fiber axis away from the UV `+U`
    /// tangent (`0.0` = along `+U`, `FRAC_PI_2` = along `+V`; default `0.0`).
    pub tangent_rotation: f32,
}

impl Default for StrandParams {
    fn default() -> Self {
        Self::new()
    }
}

impl StrandParams {
    /// Creates default dual-lobe strand parameters suitable for lustrous brushed microfiber or
    /// fine hair (`primary_shift = -0.12`, `primary_gloss = 0.72`, `secondary_shift = +0.22`,
    /// `secondary_gloss = 0.42`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            primary_shift: -0.12,
            primary_gloss: 0.72,
            primary_strength: 0.90,
            secondary_shift: 0.22,
            secondary_gloss: 0.42,
            secondary_tint: [1.0, 0.85, 0.72],
            secondary_strength: 0.65,
            velvet_fuzz: 0.0,
            tangent_rotation: 0.0,
        }
    }

    /// Preset: plush **Velvet** microfiber with soft dual-lobe nap highlights and strong grazing
    /// Charlie retro-reflection (`velvet_fuzz` clamped to `0.0..=2.0`).
    #[inline]
    pub const fn velvet(velvet_fuzz: f32) -> Self {
        Self {
            primary_shift: -0.08,
            primary_gloss: 0.34,
            primary_strength: 0.32,
            secondary_shift: 0.16,
            secondary_gloss: 0.22,
            secondary_tint: [1.0, 0.68, 0.72],
            secondary_strength: 0.45,
            velvet_fuzz: clamp_finite(velvet_fuzz, 0.0, 2.0, 1.0),
            tangent_rotation: 0.0,
        }
    }

    /// Preset: **Brushed Silk** with a crisp primary specular band and luminous colored secondary
    /// lobe from an sRGB `0xRRGGBB` `secondary_tint_hex`.
    #[inline]
    pub fn silk(primary_gloss: f32, secondary_tint_hex: u32) -> Self {
        Self {
            primary_shift: -0.14,
            primary_gloss: clamp_finite(primary_gloss, 0.0, 1.0, 0.78),
            primary_strength: 1.0,
            secondary_shift: 0.20,
            secondary_gloss: 0.48,
            secondary_tint: srgb_to_linear(hex_rgb(secondary_tint_hex)),
            secondary_strength: 0.85,
            velvet_fuzz: 0.18,
            tangent_rotation: 0.0,
        }
    }

    /// Preset: **Hair / Golden Strand** with classic Kajiya–Kay / Marschner opposite-sign cuticle
    /// shifts (`primary_shift`, `secondary_shift = -primary_shift * 1.65`) and tinted secondary
    /// TRT lobe from an sRGB `0xRRGGBB` `secondary_tint_hex`.
    #[inline]
    pub fn hair(primary_shift: f32, primary_gloss: f32, secondary_tint_hex: u32) -> Self {
        let shift1 = clamp_finite(primary_shift, -1.0, 1.0, -0.15);
        let shift2 = clamp_finite(-shift1 * 1.65, -1.0, 1.0, 0.25);
        Self {
            primary_shift: shift1,
            primary_gloss: clamp_finite(primary_gloss, 0.0, 1.0, 0.80),
            primary_strength: 1.05,
            secondary_shift: shift2,
            secondary_gloss: 0.45,
            secondary_tint: srgb_to_linear(hex_rgb(secondary_tint_hex)),
            secondary_strength: 0.90,
            velvet_fuzz: 0.05,
            tangent_rotation: 0.0,
        }
    }

    /// Derives a dual-lobe Kajiya–Kay [`StrandParams`] approximation from physically-based
    /// [`super::MarschnerHairParams`] (`-2 * cuticle_tilt` primary `R` shift and `+4 * cuticle_tilt`
    /// pigment-absorbed secondary `TRT` shift).
    #[inline]
    pub fn from_marschner(hair: super::MarschnerHairParams) -> Self {
        hair.to_strand_params()
    }

    /// Sets the primary lobe tangent shift in `-1.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_primary_shift(mut self, shift: f32) -> Self {
        self.primary_shift = clamp_finite(shift, -1.0, 1.0, 0.0);
        self
    }

    /// Sets the primary lobe specular glossiness in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_primary_gloss(mut self, gloss: f32) -> Self {
        self.primary_gloss = clamp_finite(gloss, 0.0, 1.0, 0.72);
        self
    }

    /// Sets the primary lobe intensity multiplier in `0.0..=2.0`.
    #[inline]
    #[must_use]
    pub const fn with_primary_strength(mut self, strength: f32) -> Self {
        self.primary_strength = clamp_finite(strength, 0.0, 2.0, 0.90);
        self
    }

    /// Sets the secondary lobe tangent shift in `-1.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_secondary_shift(mut self, shift: f32) -> Self {
        self.secondary_shift = clamp_finite(shift, -1.0, 1.0, 0.22);
        self
    }

    /// Sets the secondary lobe specular glossiness in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_secondary_gloss(mut self, gloss: f32) -> Self {
        self.secondary_gloss = clamp_finite(gloss, 0.0, 1.0, 0.42);
        self
    }

    /// Sets the secondary lobe tint from an sRGB `0xRRGGBB` hex color.
    #[inline]
    #[must_use]
    pub fn with_secondary_tint(self, hex_srgb: u32) -> Self {
        self.with_secondary_tint_linear(srgb_to_linear(hex_rgb(hex_srgb)))
    }

    /// Sets the secondary lobe tint from a **linear** RGB triple (clamped to `0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_secondary_tint_linear(mut self, linear_rgb: [f32; 3]) -> Self {
        self.secondary_tint = [
            clamp_finite(linear_rgb[0], 0.0, 1.0, 1.0),
            clamp_finite(linear_rgb[1], 0.0, 1.0, 1.0),
            clamp_finite(linear_rgb[2], 0.0, 1.0, 1.0),
        ];
        self
    }

    /// Sets the secondary lobe intensity multiplier in `0.0..=2.0`.
    #[inline]
    #[must_use]
    pub const fn with_secondary_strength(mut self, strength: f32) -> Self {
        self.secondary_strength = clamp_finite(strength, 0.0, 2.0, 0.65);
        self
    }

    /// Sets the grazing microfiber velvet fuzz / Charlie retro-reflection boost in `0.0..=2.0`.
    #[inline]
    #[must_use]
    pub const fn with_velvet_fuzz(mut self, fuzz: f32) -> Self {
        self.velvet_fuzz = clamp_finite(fuzz, 0.0, 2.0, 0.0);
        self
    }

    /// Sets the counter-clockwise fiber axis rotation in radians away from the UV `+U` tangent.
    #[inline]
    #[must_use]
    pub const fn with_tangent_rotation(mut self, radians: f32) -> Self {
        self.tangent_rotation = if radians.is_finite() { radians } else { 0.0 };
        self
    }

    /// Returns a sanitized copy with every field clamped to its valid shader range.
    #[inline]
    pub const fn clamped(self) -> Self {
        Self {
            primary_shift: clamp_finite(self.primary_shift, -1.0, 1.0, -0.12),
            primary_gloss: clamp_finite(self.primary_gloss, 0.0, 1.0, 0.72),
            primary_strength: clamp_finite(self.primary_strength, 0.0, 2.0, 0.90),
            secondary_shift: clamp_finite(self.secondary_shift, -1.0, 1.0, 0.22),
            secondary_gloss: clamp_finite(self.secondary_gloss, 0.0, 1.0, 0.42),
            secondary_tint: [
                clamp_finite(self.secondary_tint[0], 0.0, 1.0, 1.0),
                clamp_finite(self.secondary_tint[1], 0.0, 1.0, 0.85),
                clamp_finite(self.secondary_tint[2], 0.0, 1.0, 0.72),
            ],
            secondary_strength: clamp_finite(self.secondary_strength, 0.0, 2.0, 0.65),
            velvet_fuzz: clamp_finite(self.velvet_fuzz, 0.0, 2.0, 0.0),
            tangent_rotation: if self.tangent_rotation.is_finite() {
                self.tangent_rotation
            } else {
                0.0
            },
        }
    }
}

#[inline]
const fn clamp_finite(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

impl StandardMaterial {
    /// Enables dual-lobe anisotropic strand (Kajiya–Kay / Marschner) and grazing microfiber velvet
    /// shading on this material, routing it to the `FullPhysical` PBR shader.
    #[inline]
    #[must_use]
    pub const fn with_strand(mut self, strand: StrandParams) -> Self {
        self.strand = Some(strand.clamped());
        self
    }

    /// Whether dual-lobe anisotropic strand / velvet shading is active on this material.
    #[inline]
    pub const fn has_strand(&self) -> bool {
        self.strand.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strand_is_disabled_by_default_and_enabled_by_builder() {
        let plain = StandardMaterial::default();
        assert!(!plain.has_strand());
        assert!(plain.strand.is_none());

        let hair = StandardMaterial::dielectric_hex(0xd4a44a, 0.35)
            .with_strand(StrandParams::hair(-0.18, 0.85, 0xffc864));
        assert!(hair.has_strand());
        let p = hair.strand.unwrap_or_default();
        assert!((p.primary_shift - (-0.18)).abs() < 1e-6);
        assert!(p.secondary_shift > 0.0);
        assert!((p.primary_gloss - 0.85).abs() < 1e-6);
    }

    #[test]
    fn strand_builders_clamp_non_finite_and_out_of_range_values() {
        let s = StrandParams::new()
            .with_primary_shift(5.0)
            .with_primary_gloss(-1.0)
            .with_primary_strength(f32::NAN)
            .with_secondary_shift(-9.0)
            .with_secondary_gloss(4.0)
            .with_secondary_tint_linear([-0.5, 2.0, f32::INFINITY])
            .with_secondary_strength(99.0)
            .with_velvet_fuzz(-2.0)
            .with_tangent_rotation(f32::NAN);
        assert_eq!(s.primary_shift, 1.0);
        assert_eq!(s.primary_gloss, 0.0);
        assert!((s.primary_strength - 0.90).abs() < 1e-6);
        assert_eq!(s.secondary_shift, -1.0);
        assert_eq!(s.secondary_gloss, 1.0);
        assert_eq!(s.secondary_tint, [0.0, 1.0, 1.0]);
        assert_eq!(s.secondary_strength, 2.0);
        assert_eq!(s.velvet_fuzz, 0.0);
        assert_eq!(s.tangent_rotation, 0.0);
    }

    #[test]
    fn velvet_and_silk_presets_set_expected_lobes() {
        let velvet = StrandParams::velvet(1.35);
        assert!((velvet.velvet_fuzz - 1.35).abs() < 1e-6);
        assert!(velvet.primary_shift < 0.0 && velvet.secondary_shift > 0.0);

        let silk = StrandParams::silk(0.82, 0xf2d2a0);
        assert!((silk.primary_gloss - 0.82).abs() < 1e-6);
        assert!(silk.secondary_tint[0] > silk.secondary_tint[2]);
    }
}
