//! Surface detail for [`StandardMaterial`]: a finer [`DetailMap`] tiled over the base maps, and
//! [`Parallax`] occlusion mapping that makes a height map look recessed.
//!
//! The functions here are the reference for what the renderer's lit shader computes per pixel,
//! and are tested on the CPU.

use glam::{Vec2, Vec3};

use super::StandardMaterial;
use crate::texture::TextureId;

/// The byte a [`DetailMap`] texture stores for "no change": a detail albedo of `128` leaves the
/// base albedo as it is, and a detail normal of `(128, 128)` leaves the base normal.
pub const DETAIL_NEUTRAL: u8 = 128;

/// Most layers [`Parallax`] marches through per pixel.
pub const MAX_PARALLAX_STEPS: u32 = 64;

/// Smallest cosine between the view and the surface normal that [`Parallax`] marches at. A
/// view closer to grazing shifts the texture as if at this angle, so the offset stays finite.
pub const PARALLAX_MIN_COS: f32 = 0.08;

/// A finer texture tiled over a material's base maps, at its own scale, to hide how the base
/// textures repeat at a distance and to add grain up close.
///
/// Its texture packs both layers in one RGBA8 image (see [`crate::Texture2D::pack_detail_map`]).
/// The texels are data, not colour: the renderer reads the stored bytes whatever the texture's
/// sRGB flag, so [`crate::Texture2D::from_rgba8`] (sRGB by default) and
/// [`crate::Texture2D::from_linear_rgba8`] build the same detail map. Author the bytes directly
/// rather than through a colour transform, with every channel's "no change" at
/// [`DETAIL_NEUTRAL`] (`128`, which an sRGB decode would otherwise have read as about `0.22`):
///
/// - **R:** detail albedo, a grey multiplied into the base albedo. [`DETAIL_NEUTRAL`] (mid-grey)
///   changes nothing; `255` doubles the albedo and `0` blackens it.
/// - **G, B:** detail normal, tangent-space `x` and `y` with [`DETAIL_NEUTRAL`] as `0`, blended
///   over the base normal by reoriented normal mapping.
/// - **A:** unused.
///
/// The texture is sampled with its own sampler, so give it [`crate::TextureWrap::Repeat`] and
/// mipmaps. Its mip chain averages toward neutral, so the detail fades out where its texels get
/// smaller than a pixel rather than shimmering.
///
/// Static and instanced meshes draw it; skinned and vertex-animated meshes ignore it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetailMap {
    /// The packed detail texture.
    pub texture: TextureId,
    /// Repeats of the detail texture per repeat of the base maps (default `[4.0, 4.0]`).
    pub uv_scale: [f32; 2],
    /// Offset of the detail texture, in its own repeats (default `[0.0, 0.0]`).
    pub uv_offset: [f32; 2],
    /// How much of the detail albedo applies, `0.0..=1.0` (default `1.0`).
    pub albedo_strength: f32,
    /// How much of the detail normal applies, `0.0..=1.0` (default `1.0`).
    pub normal_strength: f32,
    /// Whether the alpha channel of the material's [`StandardMaterial::roughness_map`] masks the
    /// detail (`0` none of it, `255` all of it), in the base UVs. Without a roughness map the
    /// mask is `1.0` everywhere. Default `false`.
    pub masked: bool,
}

impl DetailMap {
    /// The detail texture `texture` repeated four times per base repeat, at full strength.
    #[inline]
    pub const fn new(texture: TextureId) -> Self {
        Self {
            texture,
            uv_scale: [4.0, 4.0],
            uv_offset: [0.0, 0.0],
            albedo_strength: 1.0,
            normal_strength: 1.0,
            masked: false,
        }
    }

    /// Repeats the detail texture `u` by `v` times per repeat of the base maps.
    #[inline]
    #[must_use]
    pub const fn with_uv_scale(mut self, u: f32, v: f32) -> Self {
        self.uv_scale = [u, v];
        self
    }

    /// Offsets the detail texture by `(u, v)` of its own repeats.
    #[inline]
    #[must_use]
    pub const fn with_uv_offset(mut self, u: f32, v: f32) -> Self {
        self.uv_offset = [u, v];
        self
    }

    /// Sets how much of the detail albedo applies (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_albedo_strength(mut self, strength: f32) -> Self {
        self.albedo_strength = strength;
        self
    }

    /// Sets how much of the detail normal applies (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_normal_strength(mut self, strength: f32) -> Self {
        self.normal_strength = strength;
        self
    }

    /// Masks the detail by the alpha of the material's roughness map (see [`Self::masked`]).
    #[inline]
    #[must_use]
    pub const fn with_mask(mut self, masked: bool) -> Self {
        self.masked = masked;
        self
    }

    /// Whether the detail changes anything: either strength is above zero.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.albedo_strength > 0.0 || self.normal_strength > 0.0
    }
}

/// The factor a detail texel `r` (the red byte) multiplies the base albedo by, with `weight`
/// (strength times mask, `0.0..=1.0`) of it applied: exactly `1.0` at [`DETAIL_NEUTRAL`] or
/// zero weight, `2 - 2 / 256` at `255` and `0.0` at `0` with full weight.
#[inline]
pub fn detail_albedo_factor(r: u8, weight: f32) -> f32 {
    let full = f32::from(r) / f32::from(DETAIL_NEUTRAL);
    1.0 + (full - 1.0) * weight.clamp(0.0, 1.0)
}

/// The unit tangent-space normal a detail texel's green and blue bytes encode, its `x` and `y`
/// tilted by `weight` (`0.0..=1.0`): `+Z` at [`DETAIL_NEUTRAL`] or zero weight.
#[inline]
pub fn decode_detail_normal(g: u8, b: u8, weight: f32) -> Vec3 {
    let decode = |byte: u8| (f32::from(byte) - f32::from(DETAIL_NEUTRAL)) / 127.0;
    let xy = Vec2::new(decode(g), decode(b)) * weight.clamp(0.0, 1.0);
    let z = (1.0 - xy.length_squared()).max(0.0).sqrt();
    Vec3::new(xy.x, xy.y, z).normalize_or(Vec3::Z)
}

/// The base tangent-space normal `base` with the `detail` normal laid over it by reoriented
/// normal mapping: `detail` is rotated from `+Z` onto `base`, so its bumps follow the base's
/// slopes. Both are unit vectors; a `detail` of `+Z` returns `base`, and a `base` of `+Z`
/// returns `detail`.
#[inline]
pub fn blend_detail_normal(base: Vec3, detail: Vec3) -> Vec3 {
    let t = base + Vec3::Z;
    let u = detail * Vec3::new(-1.0, -1.0, 1.0);
    (t * (t.dot(u) / t.z) - u).normalize_or(base)
}

/// Parallax occlusion mapping: a height map makes the surface look recessed by marching the
/// view ray through it, so mortar joints, floor tiles and cracks hide behind their edges when
/// seen at an angle.
///
/// The height is the **alpha of the material's [`StandardMaterial::normal_map`]**: `255` is the
/// surface, `0` is [`Self::scale`] below it (see [`crate::Texture2D::with_height_in_alpha`]). A
/// normal map without alpha reads as all surface, so it never shifts. It needs a normal map.
///
/// The ray steps through more layers when it is closer to grazing ([`Self::steps_for`]) and the
/// hit is refined between the two layers around it. The effect fades out with distance
/// ([`Self::fade_at`]); beyond [`Self::fade_end`] nothing is marched. Silhouettes keep their
/// shape, and the surface does not shadow itself. Static and instanced meshes draw it; skinned
/// and vertex-animated meshes ignore it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parallax {
    /// Depth of height `0`, in repeats of the base maps (default `0.04`: a twenty-fifth of one
    /// texture repeat). `0.0` switches it off.
    pub scale: f32,
    /// Layers marched looking straight at the surface (default `8`).
    pub min_steps: u32,
    /// Layers marched at grazing angles, at most [`MAX_PARALLAX_STEPS`] (default `32`).
    pub max_steps: u32,
    /// Distance from the camera, in world units, at which the effect starts to fade (default
    /// `10.0`).
    pub fade_start: f32,
    /// Distance from the camera, in world units, beyond which the surface is flat (default
    /// `20.0`).
    pub fade_end: f32,
}

impl Default for Parallax {
    fn default() -> Self {
        Self::new(0.04)
    }
}

impl Parallax {
    /// Parallax `scale` repeats deep, between 8 and 32 layers, fading from 10 to 20 world units.
    #[inline]
    pub const fn new(scale: f32) -> Self {
        Self {
            scale,
            min_steps: 8,
            max_steps: 32,
            fade_start: 10.0,
            fade_end: 20.0,
        }
    }

    /// Marches `min` layers looking straight at the surface and `max` at grazing angles.
    #[inline]
    #[must_use]
    pub const fn with_steps(mut self, min: u32, max: u32) -> Self {
        self.min_steps = min;
        self.max_steps = max;
        self
    }

    /// Fades the effect out between `start` and `end` world units from the camera.
    #[inline]
    #[must_use]
    pub const fn with_fade(mut self, start: f32, end: f32) -> Self {
        self.fade_start = start;
        self.fade_end = end;
        self
    }

    /// Whether it shifts anything: its scale is finite and above zero.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.scale.is_finite() && self.scale > 0.0
    }

    /// The `(min, max)` layer counts the renderer uses: each in `1..=MAX_PARALLAX_STEPS`, with
    /// `max` at least `min`.
    #[inline]
    pub fn step_range(&self) -> (u32, u32) {
        let min = self.min_steps.clamp(1, MAX_PARALLAX_STEPS);
        (min, self.max_steps.clamp(min, MAX_PARALLAX_STEPS))
    }

    /// Layers marched when the cosine between the view and the surface normal is `cos_view`:
    /// the minimum looking straight on, rising linearly to the maximum at grazing angles.
    #[inline]
    pub fn steps_for(&self, cos_view: f32) -> u32 {
        let (min, max) = self.step_range();
        let t = cos_view.clamp(0.0, 1.0);
        // Rounds half up, as the shader does with `floor(x + 0.5)`.
        (max as f32 + (min as f32 - max as f32) * t + 0.5).floor() as u32
    }

    /// Share of the effect left at `distance` world units from the camera: `1.0` up to
    /// [`Self::fade_start`], `0.0` from [`Self::fade_end`], smooth in between. When `fade_end`
    /// is not past `fade_start`, the effect is cut off at `fade_end`.
    #[inline]
    pub fn fade_at(&self, distance: f32) -> f32 {
        let span = self.fade_end - self.fade_start;
        if span <= 0.0 {
            return if distance < self.fade_end { 1.0 } else { 0.0 };
        }
        let t = ((distance - self.fade_start) / span).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    }

    /// Where the view ray entering the surface at `uv` meets the height field `height_at`
    /// (`0.0..=1.0`, `1.0` the surface), at full [`Self::scale`].
    ///
    /// `toward_eye` is the unit direction to the viewer in tangent space: `x` along `+u`, `y`
    /// along `+v`, `z` along the normal, with one UV repeat as long along `u` as along `v`. The
    /// ray drops one layer at a time until it is below the height field, then the hit is placed
    /// where the straight line between the last two layers crosses it.
    pub fn trace(&self, height_at: impl Fn(Vec2) -> f32, uv: Vec2, toward_eye: Vec3) -> Vec2 {
        if !self.is_active() || toward_eye.z <= 0.0 {
            return uv;
        }
        let steps = self.steps_for(toward_eye.z);
        let layer = 1.0 / steps as f32;
        let delta =
            -toward_eye.truncate() / toward_eye.z.max(PARALLAX_MIN_COS) * (self.scale * layer);
        let depth_at = |p: Vec2| 1.0 - height_at(p).clamp(0.0, 1.0);

        let (mut at, mut depth, mut below) = (uv, 0.0, depth_at(uv));
        let (mut prev_at, mut prev_depth, mut prev_below) = (at, depth, below);
        for _ in 0..steps {
            if depth >= below {
                break;
            }
            (prev_at, prev_depth, prev_below) = (at, depth, below);
            at += delta;
            depth += layer;
            below = depth_at(at);
        }
        let after = below - depth;
        let before = prev_below - prev_depth;
        let denom = after - before;
        let back = if denom.abs() > 1e-6 {
            (after / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        at.lerp(prev_at, back)
    }
}

impl StandardMaterial {
    /// Tiles the finer `detail` texture over the base maps (see [`DetailMap`]).
    #[inline]
    #[must_use]
    pub const fn with_detail_map(mut self, detail: DetailMap) -> Self {
        self.detail_map = Some(detail);
        self
    }

    /// Recesses the surface by the height in the alpha of its normal map (see [`Parallax`]).
    #[inline]
    #[must_use]
    pub const fn with_parallax(mut self, parallax: Parallax) -> Self {
        self.parallax = Some(parallax);
        self
    }

    /// Whether the renderer shades this material with its surface-detail shader: it has an
    /// active [`DetailMap`], an active [`Parallax`] with a normal map to read the height from,
    /// [`Self::hex_tiling`] enabled, an active [`crate::SurfaceWeathering`] layer, or an active
    /// secondary [`crate::MaterialLayer`].
    #[inline]
    pub fn has_surface_detail(&self) -> bool {
        self.detail_map.is_some_and(|d| d.is_active())
            || (self.normal_map.is_some() && self.parallax.is_some_and(|p| p.is_active()))
            || self.hex_tiling
            || self.weathering.is_some_and(|w| w.is_active())
            || self.has_material_layer()
    }
}

#[cfg(test)]
#[path = "surface_detail_tests.rs"]
mod tests;
