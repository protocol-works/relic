//! The direction atlas of a directional bake: where each texel's light comes from, and how
//! much of it comes from there.

use glam::Vec3;

use crate::texture::{Texture2D, TextureWrap};

use super::LightmapBake;

/// Length of the brightness-weighted mean direction of light that arrives evenly over a
/// hemisphere, each direction weighted by its cosine with the surface normal as a lightmap
/// texel weighs it. Light that spread out has no direction to speak of.
const EVEN_HEMISPHERE: f32 = 2.0 / 3.0;

/// `[x, y, z, directionality]` of a texel whose light arrives along the brightness-weighted
/// mean direction `mean` (at most unit length): the unit direction, or zero without one, and
/// `0.0` for light spread evenly over the hemisphere up to `1.0` for light from one direction.
pub(super) fn encode(mean: Vec3) -> [f32; 4] {
    let length = mean.length();
    if !length.is_finite() || length <= 1e-6 {
        return [0.0; 4];
    }
    let direction = mean / length;
    let directionality = ((length - EVEN_HEMISPHERE) / (1.0 - EVEN_HEMISPHERE)).clamp(0.0, 1.0);
    [direction.x, direction.y, direction.z, directionality]
}

/// One channel of `-1.0..=1.0` stored as `value * 0.5 + 0.5` in eight bits.
fn signed_byte(value: f32) -> u8 {
    ((value * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
}

impl LightmapBake {
    /// Whether the bake recorded where its light comes from ([`super::BakeSettings::directional`]).
    #[inline]
    pub fn is_directional(&self) -> bool {
        !self.directions.is_empty()
    }

    /// Where each texel's light comes from, in the order of [`Self::texels`]: a world-space unit
    /// direction toward the light and, last, its directionality, from `0.0` for light that
    /// arrives evenly over the hemisphere to `1.0` for light from that one direction. Texels no
    /// mesh covers hold the dilated values of their neighbours, or zero. Empty unless the bake
    /// [`Self::is_directional`].
    #[inline]
    pub fn directions(&self) -> &[[f32; 4]] {
        &self.directions
    }

    /// The direction texel at column `x` and row `y`, or `None` outside the atlas or when the
    /// bake is not directional.
    pub fn direction(&self, x: u32, y: u32) -> Option<[f32; 4]> {
        (x < self.width && y < self.height)
            .then(|| self.directions.get((y * self.width + x) as usize).copied())
            .flatten()
    }

    /// The direction atlas as a texture for [`crate::Lightmap::direction`], or `None` when no
    /// mesh was baked or the bake is not directional.
    ///
    /// Each texel stores `direction * 0.5 + 0.5` in `rgb` and the directionality in `a`, as
    /// linear eight-bit values: four bytes a texel, as many as the light atlas. Like
    /// [`Self::to_texture`] it clamps at its edges and has no mipmaps.
    pub fn to_direction_texture(&self) -> Option<Texture2D> {
        if !self.is_directional() {
            return None;
        }
        let mut rgba = Vec::with_capacity(self.directions.len() * 4);
        for [x, y, z, directionality] in &self.directions {
            rgba.extend([x, y, z].map(|axis| signed_byte(*axis)));
            rgba.push((directionality.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        Texture2D::try_from_rgba8(self.width, self.height, rgba).map(|texture| {
            texture
                .with_srgb(false)
                .with_wrap(TextureWrap::ClampToEdge)
                .with_generate_mipmaps(false)
        })
    }
}
