//! PBR-style materials ([`StandardMaterial`]), lights ([`AmbientLight`], [`DirectionalLight`]),
//! and distance [`Fog`].

use glam::Vec3;

use crate::color::{hex_rgb, srgb_to_linear};

/// Three.js-style physically-based material (`MeshStandardMaterial` analogue).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardMaterial {
    /// **Linear** RGB base color (diffuse albedo for dielectrics, specular `F0` for metals).
    pub color: [f32; 3],
    /// Metallic factor in `0.0..=1.0` (`0.0` = dielectric, `1.0` = pure conductor/metal).
    pub metallic: f32,
    /// Perceptual surface roughness in `0.04..=1.0` (`0.07` = liquid mirror, `0.9` = matte).
    pub roughness: f32,
    /// Self-illumination multiplier (`0.0` = none, `>= 1.0` = glowing emissive surface).
    pub emissive: f32,
    /// Grazing-angle rim light boost (`0.0..=1.0`, default `0.25`).
    pub rim: f32,
}

/// Alias for [`StandardMaterial`].
pub type Material = StandardMaterial;

impl Default for StandardMaterial {
    fn default() -> Self {
        Self {
            color: [0.8, 0.8, 0.8],
            metallic: 0.1,
            roughness: 0.38,
            emissive: 0.0,
            rim: 0.25,
        }
    }
}

impl StandardMaterial {
    /// Creates a material from **linear** RGB `color`, `metallic`, and `roughness`.
    #[inline]
    pub const fn new(color: [f32; 3], metallic: f32, roughness: f32) -> Self {
        Self {
            color,
            metallic,
            roughness,
            emissive: 0.0,
            rim: 0.25,
        }
    }

    /// Creates a material from an sRGB `0xRRGGBB` hex color (`metallic = 0.1`, `roughness = 0.38`).
    #[inline]
    pub fn from_hex(hex_srgb: u32) -> Self {
        Self::new(srgb_to_linear(hex_rgb(hex_srgb)), 0.1, 0.38)
    }

    /// Pure metallic conductor (`metallic = 1.0`) with perceptual `roughness`.
    #[inline]
    pub const fn metal(color: [f32; 3], roughness: f32) -> Self {
        Self::new(color, 1.0, roughness)
    }

    /// Pure metallic conductor (`metallic = 1.0`) from an sRGB `0xRRGGBB` hex color and `roughness`.
    #[inline]
    pub fn metal_hex(hex_srgb: u32, roughness: f32) -> Self {
        Self::metal(srgb_to_linear(hex_rgb(hex_srgb)), roughness)
    }

    /// Non-metallic dielectric (`metallic = 0.0`) such as ceramic, stone, or plastic.
    #[inline]
    pub const fn dielectric(color: [f32; 3], roughness: f32) -> Self {
        Self::new(color, 0.0, roughness)
    }

    /// Non-metallic dielectric (`metallic = 0.0`) from an sRGB `0xRRGGBB` hex color and `roughness`.
    #[inline]
    pub fn dielectric_hex(hex_srgb: u32, roughness: f32) -> Self {
        Self::dielectric(srgb_to_linear(hex_rgb(hex_srgb)), roughness)
    }

    /// Self-luminous glowing material.
    #[inline]
    pub const fn emissive(color: [f32; 3], strength: f32) -> Self {
        Self {
            color,
            metallic: 0.0,
            roughness: 0.25,
            emissive: strength,
            rim: 0.4,
        }
    }

    /// Self-luminous glowing material from an sRGB `0xRRGGBB` hex color and `strength`.
    #[inline]
    pub fn emissive_hex(hex_srgb: u32, strength: f32) -> Self {
        Self::emissive(srgb_to_linear(hex_rgb(hex_srgb)), strength)
    }

    /// Preset: mirror-polished **Liquid Gold** (`0xf4c75c`, `metallic = 1.0`, `roughness = 0.07`).
    #[inline]
    pub fn gold() -> Self {
        Self::metal(srgb_to_linear(hex_rgb(0xf4c75c)), 0.07).with_rim(0.35)
    }

    /// Preset: **Brushed Chrome / Titanium** (`0xd4dce6`, `metallic = 1.0`, `roughness = 0.22`).
    #[inline]
    pub fn chrome() -> Self {
        Self::metal(srgb_to_linear(hex_rgb(0xd4dce6)), 0.22).with_rim(0.30)
    }

    /// Preset: **Burnished Copper** (`0xd6754b`, `metallic = 1.0`, `roughness = 0.16`).
    #[inline]
    pub fn copper() -> Self {
        Self::metal(srgb_to_linear(hex_rgb(0xd6754b)), 0.16).with_rim(0.35)
    }

    /// Preset: **Matte Obsidian** (`0x161920`, `metallic = 0.06`, `roughness = 0.86`).
    #[inline]
    pub fn obsidian() -> Self {
        Self::new(srgb_to_linear(hex_rgb(0x161920)), 0.06, 0.86).with_rim(0.45)
    }

    /// Preset: **Satin Ceramic** (`0xf0ece3`, `metallic = 0.0`, `roughness = 0.18`).
    #[inline]
    pub fn ceramic() -> Self {
        Self::dielectric(srgb_to_linear(hex_rgb(0xf0ece3)), 0.18).with_rim(0.32)
    }

    /// Preset: **Emissive Amber Core** (`0xff9a28`, `emissive = 1.65`).
    #[inline]
    pub fn amber_core() -> Self {
        Self::emissive(srgb_to_linear(hex_rgb(0xff9a28)), 1.65)
    }

    /// Replaces the base color from an sRGB `0xRRGGBB` hex literal.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the metallic factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic;
        self
    }

    /// Sets perceptual roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Sets self-illumination strength (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_emissive(mut self, emissive: f32) -> Self {
        self.emissive = emissive;
        self
    }

    /// Sets grazing-angle rim intensity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_rim(mut self, rim: f32) -> Self {
        self.rim = rim;
        self
    }
}

/// Hemisphere / ambient studio fill light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientLight {
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Intensity multiplier.
    pub intensity: f32,
}

impl Default for AmbientLight {
    fn default() -> Self {
        Self::new(0xffffff, 0.36)
    }
}

impl AmbientLight {
    /// Creates an ambient light from an sRGB `0xRRGGBB` hex color and `intensity`.
    pub fn new(hex_srgb: u32, intensity: f32) -> Self {
        Self {
            color: srgb_to_linear(hex_rgb(hex_srgb)),
            intensity: intensity.max(0.0),
        }
    }
}

/// Primary directional key light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Direction *towards* the light source in world space.
    pub direction: Vec3,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Radiance multiplier.
    pub intensity: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self::new(Vec3::new(-0.45, 0.80, 0.70), 1.15)
    }
}

impl DirectionalLight {
    /// Creates a white directional light shining from `direction` with `intensity`.
    pub fn new(direction: Vec3, intensity: f32) -> Self {
        Self {
            direction: direction.normalize_or(Vec3::Y),
            color: [1.0, 1.0, 1.0],
            intensity: intensity.max(0.0),
        }
    }

    /// Tints the light with an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }
}

/// Linear distance fog blending distant surfaces into `color`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fog {
    /// **Linear** RGB fog color.
    pub color: [f32; 3],
    /// Distance from the camera where fog begins.
    pub near: f32,
    /// Distance where fog reaches 100%.
    pub far: f32,
}

impl Fog {
    /// Creates linear distance fog from an sRGB `0xRRGGBB` hex color and `[near, far]` range.
    pub fn new(hex_srgb: u32, near: f32, far: f32) -> Self {
        Self {
            color: srgb_to_linear(hex_rgb(hex_srgb)),
            near,
            far,
        }
    }

    /// Creates linear distance fog from an already-linear RGB triple.
    pub const fn from_linear(color: [f32; 3], near: f32, far: f32) -> Self {
        Self { color, near, far }
    }
}
