//! PBR-style materials ([`StandardMaterial`]), custom WGSL [`ShaderMaterial`], surface
//! [`BlendMode`]s, lights ([`AmbientLight`], [`HemisphereLight`], [`DirectionalLight`],
//! [`PointLight`], [`SpotLight`]), and distance [`Fog`].

use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;

use glam::Vec3;

use crate::color::{hex_rgb, srgb_to_linear};
use crate::texture::TextureId;

/// Surface blending mode for materials, sprites, lines, and point clouds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    /// Fully opaque surface rendered in the opaque depth-writing pass.
    #[default]
    Opaque,
    /// Straight-alpha compositing (`src_alpha`, `1 - src_alpha`).
    Alpha,
    /// Additive energy-accumulating glow (`src_alpha`, `1`).
    Additive,
}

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
    /// Overall surface opacity in `0.0..=1.0` (`1.0` = fully opaque).
    pub opacity: f32,
    /// Compositing mode (`Opaque`, `Alpha`, or `Additive`).
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer (`true` for opaque surfaces, `false` for translucent).
    pub depth_write: bool,
    /// Disables backface culling during rendering and [`crate::Scene::pick`] raycasting.
    pub double_sided: bool,
    /// Renders triangle edges as a wireframe overlay.
    pub wireframe: bool,
    /// UV tiling multiplier `[u_scale, v_scale]` (`[1.0, 1.0]` by default).
    pub uv_scale: [f32; 2],
    /// UV translation offset `[u_offset, v_offset]` (`[0.0, 0.0]` by default).
    pub uv_offset: [f32; 2],
    /// Optional base color / albedo texture (`srgb = true`), modulated by [`Self::color`] and [`Self::opacity`].
    pub albedo_map: Option<TextureId>,
    /// Optional tangent-space normal map (`srgb = false`).
    pub normal_map: Option<TextureId>,
    /// Optional linear roughness map (`srgb = false`, green channel multiplies [`Self::roughness`]).
    pub roughness_map: Option<TextureId>,
    /// Optional emissive color map (`srgb = true`, multiplied by [`Self::emissive`]).
    pub emissive_map: Option<TextureId>,
    /// Tangent-space normal perturbation strength (`1.0` = authored strength, `0.0` = flat).
    pub normal_scale: f32,
}

/// Alias for [`StandardMaterial`].
pub type Material = StandardMaterial;

impl Default for StandardMaterial {
    fn default() -> Self {
        Self::new([0.8, 0.8, 0.8], 0.1, 0.38)
    }
}

impl StandardMaterial {
    /// Creates an opaque material from **linear** RGB `color`, `metallic`, and `roughness`.
    #[inline]
    pub const fn new(color: [f32; 3], metallic: f32, roughness: f32) -> Self {
        Self {
            color,
            metallic,
            roughness,
            emissive: 0.0,
            rim: 0.25,
            opacity: 1.0,
            blend_mode: BlendMode::Opaque,
            depth_write: true,
            double_sided: false,
            wireframe: false,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            albedo_map: None,
            normal_map: None,
            roughness_map: None,
            emissive_map: None,
            normal_scale: 1.0,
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
        Self::new(color, 0.0, 0.25)
            .with_emissive(strength)
            .with_rim(0.4)
    }

    /// Self-luminous glowing material from an sRGB `0xRRGGBB` hex color and `strength`.
    #[inline]
    pub fn emissive_hex(hex_srgb: u32, strength: f32) -> Self {
        Self::emissive(srgb_to_linear(hex_rgb(hex_srgb)), strength)
    }

    /// Preset: glossy translucent **Glass** dielectric from an sRGB `0xRRGGBB` tint and `opacity`.
    #[inline]
    pub fn glass(hex_srgb: u32, opacity: f32) -> Self {
        Self::dielectric_hex(hex_srgb, 0.06)
            .with_rim(0.55)
            .transparent(opacity)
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

    /// Sets surface opacity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Configures straight-alpha transparency (`blend_mode = BlendMode::Alpha`, `depth_write = false`).
    #[inline]
    #[must_use]
    pub const fn transparent(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self.blend_mode = BlendMode::Alpha;
        self.depth_write = false;
        self
    }

    /// Configures additive glow blending (`blend_mode = BlendMode::Additive`, `depth_write = false`).
    #[inline]
    #[must_use]
    pub const fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Replaces the surface [`BlendMode`].
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Controls whether this material writes to the depth buffer.
    #[inline]
    #[must_use]
    pub const fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Enables or disables two-sided rendering and raycast picking.
    #[inline]
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Enables or disables wireframe rendering.
    #[inline]
    #[must_use]
    pub const fn with_wireframe(mut self, wireframe: bool) -> Self {
        self.wireframe = wireframe;
        self
    }

    /// Sets UV tiling scale `(u, v)`.
    #[inline]
    #[must_use]
    pub const fn with_uv_scale(mut self, u: f32, v: f32) -> Self {
        self.uv_scale = [u, v];
        self
    }

    /// Sets UV translation offset `(u, v)`.
    #[inline]
    #[must_use]
    pub const fn with_uv_offset(mut self, u: f32, v: f32) -> Self {
        self.uv_offset = [u, v];
        self
    }

    /// Alias for [`Self::with_albedo_map`] (Three.js `map` convention).
    #[inline]
    #[must_use]
    pub const fn with_map(self, id: TextureId) -> Self {
        self.with_albedo_map(id)
    }

    /// Attaches an sRGB base color / albedo texture.
    #[inline]
    #[must_use]
    pub const fn with_albedo_map(mut self, id: TextureId) -> Self {
        self.albedo_map = Some(id);
        self
    }

    /// Attaches a linear tangent-space normal map.
    #[inline]
    #[must_use]
    pub const fn with_normal_map(mut self, id: TextureId) -> Self {
        self.normal_map = Some(id);
        self
    }

    /// Sets the tangent-space normal perturbation multiplier.
    #[inline]
    #[must_use]
    pub const fn with_normal_scale(mut self, scale: f32) -> Self {
        self.normal_scale = scale;
        self
    }

    /// Attaches a linear perceptual roughness map.
    #[inline]
    #[must_use]
    pub const fn with_roughness_map(mut self, id: TextureId) -> Self {
        self.roughness_map = Some(id);
        self
    }

    /// Attaches an sRGB emissive texture.
    #[inline]
    #[must_use]
    pub const fn with_emissive_map(mut self, id: TextureId) -> Self {
        self.emissive_map = Some(id);
        self
    }

    /// Whether this material requires transparent sorting / non-opaque blending.
    #[inline]
    pub fn is_transparent(&self) -> bool {
        self.blend_mode != BlendMode::Opaque || self.opacity < 1.0
    }
}

/// Custom WGSL shader material (`THREE.ShaderMaterial` analogue) with up to 16 `vec4<f32>`
/// user uniform slots and up to 4 bound 2D textures.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderMaterial {
    /// WGSL source code (either a complete module with `vs_main` + `fs_main` or fragment-only).
    pub wgsl: Arc<str>,
    /// When `true`, `relic-render` prepends the standard vertex prelude before [`Self::wgsl`].
    pub is_fragment_only: bool,
    /// Sixteen general-purpose `vec4<f32>` user uniform slots (`model.custom[0..16]`).
    pub uniforms: [[f32; 4]; 16],
    /// Up to four optional 2D textures (`tex0..tex3`).
    pub textures: [Option<TextureId>; 4],
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether this shader writes to the depth buffer.
    pub depth_write: bool,
    /// Disables backface culling during rendering and raycast picking.
    pub double_sided: bool,
}

impl ShaderMaterial {
    /// Creates an opaque custom shader material from a complete WGSL module defining both
    /// `@vertex fn vs_main` and `@fragment fn fs_main`.
    pub fn new(full_wgsl: impl Into<Arc<str>>) -> Self {
        Self {
            wgsl: full_wgsl.into(),
            is_fragment_only: false,
            uniforms: [[0.0; 4]; 16],
            textures: [None; 4],
            blend_mode: BlendMode::Opaque,
            depth_write: true,
            double_sided: false,
        }
    }

    /// Creates an opaque custom shader material from fragment-only WGSL defining
    /// `@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32>`, using Relic's standard
    /// scene/model bindings and vertex transform prelude.
    pub fn from_fragment(fragment_wgsl: impl Into<Arc<str>>) -> Self {
        Self {
            wgsl: fragment_wgsl.into(),
            is_fragment_only: true,
            uniforms: [[0.0; 4]; 16],
            textures: [None; 4],
            blend_mode: BlendMode::Opaque,
            depth_write: true,
            double_sided: false,
        }
    }

    /// Sets `uniforms[slot]` to `value` (no-op when `slot >= 16`).
    #[inline]
    #[must_use]
    pub fn with_uniform(mut self, slot: usize, value: [f32; 4]) -> Self {
        if let Some(target) = self.uniforms.get_mut(slot) {
            *target = value;
        }
        self
    }

    /// Converts sRGB `hex_srgb` to linear RGB and stores `[r, g, b, w]` in `uniforms[slot]`
    /// (no-op when `slot >= 16`).
    #[inline]
    #[must_use]
    pub fn with_uniform_color_hex(mut self, slot: usize, hex_srgb: u32, w: f32) -> Self {
        if let Some(target) = self.uniforms.get_mut(slot) {
            let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
            *target = [r, g, b, w];
        }
        self
    }

    /// Binds `id` into texture slot `slot` (`0..4`; no-op when `slot >= 4`).
    #[inline]
    #[must_use]
    pub fn with_texture(mut self, slot: usize, id: TextureId) -> Self {
        if let Some(target) = self.textures.get_mut(slot) {
            *target = Some(id);
        }
        self
    }

    /// Replaces the surface [`BlendMode`].
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Configures straight-alpha blending (`BlendMode::Alpha`, `depth_write = false`).
    #[inline]
    #[must_use]
    pub const fn transparent(mut self) -> Self {
        self.blend_mode = BlendMode::Alpha;
        self.depth_write = false;
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[inline]
    #[must_use]
    pub const fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Controls whether draws write to the depth buffer.
    #[inline]
    #[must_use]
    pub const fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Enables or disables two-sided rendering and picking.
    #[inline]
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Whether this shader uses a non-opaque blend mode.
    #[inline]
    pub fn is_transparent(&self) -> bool {
        self.blend_mode != BlendMode::Opaque
    }
}

/// Uniform ambient studio fill light.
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

/// Two-color sky-to-ground ambient hemisphere light (`THREE.HemisphereLight` analogue).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HemisphereLight {
    /// **Linear** RGB radiance from the sky direction (`+up`).
    pub sky_color: [f32; 3],
    /// **Linear** RGB bounce radiance from the ground direction (`-up`).
    pub ground_color: [f32; 3],
    /// Unit sky-pole direction in world space (defaults to [`Vec3::Y`]).
    pub up: Vec3,
    /// Radiance multiplier.
    pub intensity: f32,
}

impl HemisphereLight {
    /// Creates a hemisphere light from sRGB `0xRRGGBB` `sky_hex` and `ground_hex` colors.
    pub fn new(sky_hex: u32, ground_hex: u32, intensity: f32) -> Self {
        Self {
            sky_color: srgb_to_linear(hex_rgb(sky_hex)),
            ground_color: srgb_to_linear(hex_rgb(ground_hex)),
            up: Vec3::Y,
            intensity: intensity.max(0.0),
        }
    }

    /// Creates a hemisphere light from already-linear sky and ground RGB colors.
    pub fn from_linear(sky_color: [f32; 3], ground_color: [f32; 3], intensity: f32) -> Self {
        Self {
            sky_color,
            ground_color,
            up: Vec3::Y,
            intensity: intensity.max(0.0),
        }
    }

    /// Replaces the world-space sky axis (normalized; falls back to [`Vec3::Y`] if zero).
    #[must_use]
    pub fn with_up(mut self, up: Vec3) -> Self {
        self.up = up.normalize_or(Vec3::Y);
        self
    }
}

/// Directional sun / studio key light with optional orthographic shadow-map casting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Unit direction *towards* the light source in world space.
    pub direction: Vec3,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Radiance multiplier.
    pub intensity: f32,
    /// Whether this light renders into the shadow atlas.
    pub cast_shadow: bool,
    /// Depth comparison bias preventing shadow acne (default `0.0015`).
    pub shadow_bias: f32,
    /// Orthographic shadow frustum half-extent in world units (`0.0` = auto-fit to scene bounds).
    pub shadow_extent: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self::new(Vec3::new(-0.45, 0.80, 0.70), 1.15)
    }
}

impl DirectionalLight {
    /// Creates a white directional light shining from `direction` (vector *towards* the light)
    /// with `intensity` and shadows disabled by default.
    pub fn new(direction: Vec3, intensity: f32) -> Self {
        Self {
            direction: direction.normalize_or(Vec3::Y),
            color: [1.0, 1.0, 1.0],
            intensity: intensity.max(0.0),
            cast_shadow: false,
            shadow_bias: 0.0015,
            shadow_extent: 0.0,
        }
    }

    /// Tints the light with an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Enables or disables orthographic PCF shadow casting.
    #[inline]
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Sets the shadow depth comparison bias.
    #[inline]
    #[must_use]
    pub const fn with_shadow_bias(mut self, shadow_bias: f32) -> Self {
        self.shadow_bias = shadow_bias;
        self
    }

    /// Sets the orthographic shadow frustum half-extent (`0.0` = auto-fit scene bounds).
    #[inline]
    #[must_use]
    pub const fn with_shadow_extent(mut self, extent: f32) -> Self {
        self.shadow_extent = if extent > 0.0 { extent } else { 0.0 };
        self
    }
}

/// Omnidirectional point light with smooth finite-range attenuation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    /// World-space light position.
    pub position: Vec3,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Luminous intensity multiplier.
    pub intensity: f32,
    /// Cutoff attenuation radius in world units (`> 0.0`).
    pub range: f32,
}

impl PointLight {
    /// Creates a point light at `position` from an sRGB `0xRRGGBB` color, `intensity`, and `range`.
    pub fn new(position: Vec3, hex_srgb: u32, intensity: f32, range: f32) -> Self {
        Self::from_linear(
            position,
            srgb_to_linear(hex_rgb(hex_srgb)),
            intensity,
            range,
        )
    }

    /// Creates a point light from an already-linear RGB triple.
    pub fn from_linear(position: Vec3, color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            position,
            color,
            intensity: intensity.max(0.0),
            range: range.max(1e-3),
        }
    }

    /// Tints the point light from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Replaces the world-space position.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Replaces the attenuation range (`> 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_range(mut self, range: f32) -> Self {
        self.range = if range > 1e-3 { range } else { 1e-3 };
        self
    }

    /// Replaces the intensity multiplier.
    #[inline]
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = if intensity > 0.0 { intensity } else { 0.0 };
        self
    }
}

/// Cone-shaped spotlight with inner/outer penumbra angles and optional perspective shadow casting.
///
/// # Direction Convention
///
/// Unlike [`DirectionalLight::direction`] (which points *towards* the distant sun),
/// [`SpotLight::direction`] is the unit vector pointing **from [`Self::position`] towards the
/// illuminated target** (`(target - position).normalize()`, i.e. the direction the beam shines).
/// Use [`SpotLight::look_at`] to aim directly at a world-space target point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    /// World-space origin of the spotlight cone.
    pub position: Vec3,
    /// Unit beam direction pointing *from* [`Self::position`] *towards* the target.
    pub direction: Vec3,
    /// **Linear** RGB tint.
    pub color: [f32; 3],
    /// Luminous intensity multiplier.
    pub intensity: f32,
    /// Cutoff attenuation distance in world units (`> 0.0`).
    pub range: f32,
    /// Full-brightness inner cone half-angle in radians (`0.0..=outer_angle`).
    pub inner_angle: f32,
    /// Outer cutoff cone half-angle in radians (`inner_angle..FRAC_PI_2`).
    pub outer_angle: f32,
    /// Whether this spotlight renders a perspective shadow map into the shadow atlas.
    pub cast_shadow: bool,
    /// Depth comparison bias preventing shadow acne (default `0.0012`).
    pub shadow_bias: f32,
}

impl SpotLight {
    /// Creates a spotlight at `position` shining along `direction` with `outer_angle` half-cone
    /// (in radians) and `inner_angle = outer_angle * 0.72`.
    pub fn new(
        position: Vec3,
        direction: Vec3,
        hex_srgb: u32,
        intensity: f32,
        range: f32,
        outer_angle: f32,
    ) -> Self {
        let max_outer = FRAC_PI_2 - 0.01;
        let outer = outer_angle.clamp(0.01, max_outer);
        Self {
            position,
            direction: direction.normalize_or(Vec3::NEG_Y),
            color: srgb_to_linear(hex_rgb(hex_srgb)),
            intensity: intensity.max(0.0),
            range: range.max(1e-3),
            inner_angle: outer * 0.72,
            outer_angle: outer,
            cast_shadow: false,
            shadow_bias: 0.0012,
        }
    }

    /// Creates a spotlight at `position` aimed at `target` (`direction = (target - position).normalize()`).
    pub fn look_at(
        position: Vec3,
        target: Vec3,
        hex_srgb: u32,
        intensity: f32,
        range: f32,
        outer_angle: f32,
    ) -> Self {
        Self::new(
            position,
            (target - position).normalize_or(Vec3::NEG_Y),
            hex_srgb,
            intensity,
            range,
            outer_angle,
        )
    }

    /// Replaces the inner and outer cone half-angles in radians (clamped so `0 < inner <= outer < π/2`).
    #[must_use]
    pub fn with_angles(mut self, inner_angle: f32, outer_angle: f32) -> Self {
        let max_outer = FRAC_PI_2 - 0.01;
        let outer = outer_angle.clamp(0.01, max_outer);
        let inner = inner_angle.clamp(0.0, outer);
        self.inner_angle = inner;
        self.outer_angle = outer;
        self
    }

    /// Enables or disables perspective PCF shadow casting.
    #[inline]
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Sets the shadow depth comparison bias.
    #[inline]
    #[must_use]
    pub const fn with_shadow_bias(mut self, shadow_bias: f32) -> Self {
        self.shadow_bias = shadow_bias;
        self
    }

    /// Tints the spotlight from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn with_color_hex(mut self, hex_srgb: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Replaces the world-space spotlight origin.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Replaces the beam direction (normalized; falls back to [`Vec3::NEG_Y`] if zero).
    #[must_use]
    pub fn with_direction(mut self, direction: Vec3) -> Self {
        self.direction = direction.normalize_or(Vec3::NEG_Y);
        self
    }

    /// Replaces the cutoff range (`> 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_range(mut self, range: f32) -> Self {
        self.range = if range > 1e-3 { range } else { 1e-3 };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_and_shader_material_builders_configure_maps_and_transparency() {
        let tex_a = TextureId::from_raw(0);
        let tex_n = TextureId::from_raw(1);
        let tex_r = TextureId::from_raw(2);
        let tex_e = TextureId::from_raw(3);

        let mat = StandardMaterial::gold()
            .with_map(tex_a)
            .with_normal_map(tex_n)
            .with_normal_scale(0.75)
            .with_roughness_map(tex_r)
            .with_emissive_map(tex_e)
            .with_uv_scale(2.0, 3.0)
            .with_uv_offset(0.25, 0.5)
            .with_double_sided(true)
            .with_wireframe(true);
        assert!(!mat.is_transparent());
        assert_eq!(mat.albedo_map, Some(tex_a));
        assert_eq!(mat.normal_map, Some(tex_n));
        assert_eq!(mat.roughness_map, Some(tex_r));
        assert_eq!(mat.emissive_map, Some(tex_e));
        assert!(mat.double_sided);
        assert!(mat.wireframe);

        let glass = StandardMaterial::glass(0x88ccff, 0.35);
        assert!(glass.is_transparent());
        assert_eq!(glass.blend_mode, BlendMode::Alpha);
        assert!(!glass.depth_write);
        assert!((glass.opacity - 0.35).abs() < 1e-6);

        let shader = ShaderMaterial::from_fragment("@fragment fn fs_main() {}")
            .with_uniform(0, [1.0, 2.0, 3.0, 4.0])
            .with_uniform(99, [9.0; 4])
            .with_uniform_color_hex(1, 0xff0000, 0.5)
            .with_texture(0, tex_a)
            .with_texture(9, tex_n)
            .additive()
            .with_double_sided(true);
        assert!(shader.is_fragment_only);
        assert!(shader.is_transparent());
        assert_eq!(shader.blend_mode, BlendMode::Additive);
        assert!(!shader.depth_write);
        assert_eq!(shader.textures[0], Some(tex_a));
        assert!((shader.uniforms[0][3] - 4.0).abs() < 1e-6);
        assert!((shader.uniforms[1][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn lights_normalize_directions_and_clamp_parameters() {
        let dir = DirectionalLight::new(Vec3::new(0.0, 3.0, 4.0), 2.0)
            .with_cast_shadow(true)
            .with_shadow_bias(0.002)
            .with_shadow_extent(12.0);
        assert!((dir.direction.length() - 1.0).abs() < 1e-6);
        assert!(dir.cast_shadow);
        assert!((dir.shadow_extent - 12.0).abs() < 1e-6);

        let pt = PointLight::new(Vec3::ONE, 0xffaa44, 5.0, 10.0).with_range(15.0);
        assert!((pt.range - 15.0).abs() < 1e-6);

        let spot = SpotLight::look_at(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::ZERO,
            0xffffff,
            4.0,
            20.0,
            0.5,
        )
        .with_cast_shadow(true);
        assert!((spot.direction - Vec3::NEG_Y).length() < 1e-6);
        assert!(spot.inner_angle < spot.outer_angle);
        assert!(spot.cast_shadow);

        let hemi = HemisphereLight::new(0x88bbff, 0x221810, 0.6).with_up(Vec3::new(0.0, 2.0, 0.0));
        assert!((hemi.up - Vec3::Y).length() < 1e-6);
    }
}
