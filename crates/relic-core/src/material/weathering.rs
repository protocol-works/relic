//! Procedural world-space surface weathering ([`SurfaceWeathering`]): automatic accumulation of
//! snow, moss, desert dust, or verdigris patina driven by world-space surface normal, elevation,
//! AO crevices, and 3D procedural FBM noise breakup — with zero extra textures required.

use crate::color::{hex_rgb, srgb_to_linear};

use super::StandardMaterial;

/// Procedural world-space surface weathering deposit blended over a [`StandardMaterial`] in the
/// PBR fragment shader (`surface_detail` variant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceWeathering {
    /// **Linear** RGB albedo of the accumulated deposit (snow, moss, dust, patina).
    pub color: [f32; 3],
    /// Overall deposit coverage intensity in `0.0..=1.0` (`0.0` disables weathering).
    pub amount: f32,
    /// Perceptual roughness of the deposit in `0.04..=1.0`.
    pub roughness: f32,
    /// Minimum upward world-normal `N.y` threshold (`-1.0..=1.0`). Upward ledges (`N.y > slope_min`)
    /// accumulate snow/moss/dust; steep or overhanging faces stay bare.
    pub slope_min: f32,
    /// Transition width around [`Self::slope_min`] (`0.02..=1.0`, smaller = sharper snowline edge).
    pub slope_sharpness: f32,
    /// Optional world-space `Y` elevation anchor in metres (used when [`Self::height_fade`] != `0.0`).
    pub height_min: f32,
    /// Signed height fade span in metres (`0.0` = no elevation band; `> 0.0` accumulates *above*
    /// `height_min` such as alpine snowline; `< 0.0` accumulates *below* `height_min` such as
    /// rising damp/moss near ground or waterlines).
    pub height_fade: f32,
    /// World-space frequency of 3D procedural FBM noise breakup in cycles per metre (`> 0.0`).
    pub noise_scale: f32,
    /// Strength of 3D procedural noise breakup in `0.0..=1.0`.
    pub noise_strength: f32,
    /// Crevice / AO accumulation bias in `0.0..=1.0` (higher values concentrate deposits inside
    /// recessed AO cavities first).
    pub cavity_bias: f32,
}

impl Default for SurfaceWeathering {
    #[inline]
    fn default() -> Self {
        Self::dust(0.0)
    }
}

impl SurfaceWeathering {
    /// Creates a custom [`SurfaceWeathering`] layer with linear RGB `color` and `amount`.
    #[inline]
    #[must_use]
    pub const fn new(color: [f32; 3], amount: f32) -> Self {
        Self {
            color,
            amount,
            roughness: 0.85,
            slope_min: 0.25,
            slope_sharpness: 0.28,
            height_min: 0.0,
            height_fade: 0.0,
            noise_scale: 2.5,
            noise_strength: 0.45,
            cavity_bias: 0.35,
        }
    }

    /// Crisp alpine snow accumulating on upward-facing ledges (`N.y >= 0.35`).
    #[inline]
    #[must_use]
    pub const fn snow(amount: f32) -> Self {
        Self {
            color: [0.88, 0.91, 0.96],
            amount,
            roughness: 0.82,
            slope_min: 0.35,
            slope_sharpness: 0.22,
            height_min: 0.0,
            height_fade: 0.0,
            noise_scale: 2.2,
            noise_strength: 0.42,
            cavity_bias: 0.25,
        }
    }

    /// Organic forest moss accumulating on upward/sloped faces and crevices (`N.y >= 0.12`).
    #[inline]
    #[must_use]
    pub const fn moss(amount: f32) -> Self {
        Self {
            color: [0.09, 0.20, 0.05],
            amount,
            roughness: 0.78,
            slope_min: 0.12,
            slope_sharpness: 0.30,
            height_min: 0.0,
            height_fade: 0.0,
            noise_scale: 3.2,
            noise_strength: 0.55,
            cavity_bias: 0.55,
        }
    }

    /// Warm stone/desert dust settling on ledges and recesses (`N.y >= 0.22`).
    #[inline]
    #[must_use]
    pub const fn dust(amount: f32) -> Self {
        Self {
            color: [0.54, 0.46, 0.35],
            amount,
            roughness: 0.90,
            slope_min: 0.22,
            slope_sharpness: 0.35,
            height_min: 0.0,
            height_fade: 0.0,
            noise_scale: 2.8,
            noise_strength: 0.45,
            cavity_bias: 0.50,
        }
    }

    /// Oxidized bronze/copper verdigris patina concentrating in crevices and exposed faces.
    #[inline]
    #[must_use]
    pub const fn patina(amount: f32) -> Self {
        Self {
            color: [0.06, 0.28, 0.22],
            amount,
            roughness: 0.68,
            slope_min: 0.08,
            slope_sharpness: 0.35,
            height_min: 0.0,
            height_fade: 0.0,
            noise_scale: 3.4,
            noise_strength: 0.72,
            cavity_bias: 0.75,
        }
    }

    /// Sets the deposit linear RGB color.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Sets the deposit color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the deposit roughness in `0.04..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets the upward-normal slope threshold and transition width.
    #[inline]
    #[must_use]
    pub const fn with_slope(mut self, slope_min: f32, slope_sharpness: f32) -> Self {
        self.slope_min = slope_min;
        self.slope_sharpness = slope_sharpness;
        self
    }

    /// Restricts accumulation to a world-space `Y` elevation band (`fade > 0.0` above
    /// `height_min`, `fade < 0.0` below `height_min`).
    #[inline]
    #[must_use]
    pub const fn with_height_band(mut self, height_min: f32, height_fade: f32) -> Self {
        self.height_min = height_min;
        self.height_fade = height_fade;
        self
    }

    /// Sets the 3D world-space noise frequency (cycles/metre) and breakup strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_noise(mut self, scale: f32, strength: f32) -> Self {
        self.noise_scale = scale;
        self.noise_strength = strength;
        self
    }

    /// Sets the AO crevice accumulation bias in `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub const fn with_cavity_bias(mut self, cavity_bias: f32) -> Self {
        self.cavity_bias = cavity_bias;
        self
    }

    /// Whether this weathering layer produces a visible contribution.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.amount.is_finite() && self.amount > 1e-4
    }
}

impl StandardMaterial {
    /// Applies procedural world-space surface weathering (snow, moss, dust, patina) driven by
    /// world normal, elevation, AO crevices, and 3D procedural noise.
    #[inline]
    #[must_use]
    pub const fn with_weathering(mut self, weathering: SurfaceWeathering) -> Self {
        self.weathering = Some(weathering);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weathering_presets_and_activation_work() {
        assert!(!SurfaceWeathering::snow(0.0).is_active());
        assert!(SurfaceWeathering::snow(0.8).is_active());
        assert!(SurfaceWeathering::moss(0.6).is_active());
        assert!(SurfaceWeathering::dust(0.5).is_active());
        assert!(SurfaceWeathering::patina(0.7).is_active());

        let m = StandardMaterial::from_hex(0x706c64).with_weathering(
            SurfaceWeathering::snow(0.85)
                .with_height_band(1.5, 0.8)
                .with_noise(3.0, 0.5),
        );
        assert!(m.has_surface_detail());
    }
}
