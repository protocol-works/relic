//! PBR-style materials ([`StandardMaterial`], [`PhysicalMaterial`], [`MeshPhysicalMaterial`]),
//! custom WGSL [`ShaderMaterial`], surface [`BlendMode`]s, lights ([`AmbientLight`],
//! [`HemisphereLight`], [`DirectionalLight`], [`PointLight`], [`SpotLight`]), and distance [`Fog`].

use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;

use glam::camera::rh::{proj::directx, view::look_at_mat4};
use glam::{Mat4, Vec3};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::origin::WorldOrigin;
use crate::texture::TextureId;

mod hair_eye;
mod layer;
mod physical_ext;
#[cfg(feature = "pbr-strand")]
mod strand;
mod surface_detail;
mod thin_ext;
mod weathering;

pub use hair_eye::{EyeParams, MarschnerHairParams};
pub use layer::{LayerBlendMode, MaterialLayer, MaterialLayerBlend};
#[cfg(feature = "pbr-strand")]
pub use strand::StrandParams;
pub use weathering::SurfaceWeathering;

pub use surface_detail::{
    DETAIL_NEUTRAL, DetailMap, MAX_PARALLAX_STEPS, PARALLAX_MIN_COS, Parallax, blend_detail_normal,
    decode_detail_normal, detail_albedo_factor,
};
pub use thin_ext::DEFAULT_ALPHA_MIP_SCALE;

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
    /// Secondary dielectric clearcoat lacquer factor in `0.0..=1.0` (`0.0` = none, fixed `F0 = 0.04` / `IOR = 1.5`).
    pub clearcoat: f32,
    /// Perceptual roughness of the clearcoat layer in `0.04..=1.0` (default `0.08`).
    pub clearcoat_roughness: f32,
    /// Optical screen-space refractive transmission factor in `0.0..=1.0` (`0.0` = opaque).
    pub transmission: f32,
    /// Dielectric index of refraction in `1.0..=2.5` (default `1.5`; `F0 = ((ior - 1.0) / (ior + 1.0))^2`).
    pub ior: f32,
    /// Depth of the refractive volume in the units of the mesh's node (`>= 0.0`, default `0.5`):
    /// the renderer multiplies it by the node's world scale, so a scaled model keeps its look.
    pub thickness: f32,
    /// Cloth/velvet retro-reflective grazing sheen intensity in `0.0..=1.0` (`0.0` = none).
    pub sheen: f32,
    /// Perceptual roughness of the cloth sheen lobe in `0.04..=1.0` (default `0.5`).
    pub sheen_roughness: f32,
    /// **Linear** RGB tint of the grazing sheen lobe (default `[1.0, 1.0, 1.0]`).
    pub sheen_color: [f32; 3],
    /// Optional linear red-channel ambient occlusion texture (`srgb = false`).
    pub ao_map: Option<TextureId>,
    /// Ambient occlusion attenuation strength in `0.0..=1.0` (default `1.0`).
    pub ao_intensity: f32,
    /// Alpha-mask cutout threshold (`0.0` = disabled; when `> 0.0`, fragments with `alpha < alpha_cutoff` are discarded in opaque and shadow passes).
    pub alpha_cutoff: f32,
    /// Smooths the edges of an alpha cutout with multisample coverage instead of a hard discard
    /// (default `false`; see [`Self::with_alpha_to_coverage`]).
    pub alpha_to_coverage: bool,
    /// Mip-level coverage boost factor (`0.0..=2.0`, default `0.0`) scaling sampled alpha by
    /// `1.0 + alpha_mip_scale * mip_level` during `AlphaMode::Mask` cutout evaluation so distant
    /// foliage, leaves, and lattices do not thin out or disappear across mip levels (see
    /// [`Self::with_alpha_mip_scale`] and [`Self::with_cutout_mip_coverage`]).
    pub alpha_mip_scale: f32,
    /// **Linear** RGB colour white light takes on after travelling [`Self::attenuation_distance`]
    /// through a transmissive volume (default `[1.0, 1.0, 1.0]` = no absorption).
    pub attenuation_color: [f32; 3],
    /// Distance in world units at which transmitted light reaches [`Self::attenuation_color`]
    /// (`> 0.0`, default [`f32::INFINITY`] = no absorption).
    pub attenuation_distance: f32,
    /// Stretch of the specular highlight along the surface tangent in `0.0..=1.0` (`0.0` = round).
    pub anisotropy: f32,
    /// Counter-clockwise rotation in radians of the stretch direction away from the UV `+U` tangent.
    pub anisotropy_rotation: f32,
    /// Thin-film interference strength in `0.0..=1.0` (`0.0` = none).
    pub iridescence: f32,
    /// Index of refraction of the thin film in `1.0..=2.5` (default `1.3`).
    pub iridescence_ior: f32,
    /// `[minimum, maximum]` film thickness in nanometres (default `[100.0, 400.0]`). Without a
    /// thickness map the film is [`Self::iridescence_thickness`] thick everywhere.
    pub iridescence_thickness_range: [f32; 2],
    /// Draws only the shadows falling on the surface (see [`crate::ShadowMaterial`], which is
    /// the way to set this up).
    pub shadow_catcher: bool,
    /// Share of the diffuse light that crosses a thin surface instead of bouncing off it, in
    /// `0.0..=1.0` (`0.0` = opaque; see [`Self::with_translucency`]).
    pub translucency: f32,
    /// **Linear** RGB tint of the light that crosses the surface (default `[1.0, 1.0, 1.0]`).
    pub translucency_color: [f32; 3],
    /// A finer texture tiled over the base maps (see [`DetailMap`]; default `None`).
    pub detail_map: Option<DetailMap>,
    /// Parallax occlusion mapping from the height in the normal map's alpha (see
    /// [`Parallax`]; default `None`).
    pub parallax: Option<Parallax>,
    /// Procedural world-space surface weathering (snow, moss, dust, patina; default `None`).
    pub weathering: Option<SurfaceWeathering>,
    /// Optional secondary height-contrasted PBR material layer (moss, snow, rust, dust, puddles;
    /// default `None`, zero extra cost when unused; see [`Self::with_layer`]).
    pub layer: Option<MaterialLayer>,
    /// Surface wetness / puddle saturation in `0.0..=1.0` (`0.0` = dry, `1.0` = soaked; see
    /// [`Self::with_wetness`]).
    pub wetness: f32,
    /// Stochastic microfacet glint sparkle intensity (`0.0` = disabled, default `0.0`; see
    /// [`Self::with_glints`]).
    pub glint_strength: f32,
    /// UV-space microfacet cell density for stochastic glints (default `64.0`; see
    /// [`Self::with_glints`]).
    pub glint_density: f32,
    /// Enables real-time Mikkelsen 3-tap hex-grid stochastic UV sampling to eliminate visible
    /// texture tiling repetition without lookup textures (default `false`; see
    /// [`Self::with_hex_tiling`]).
    pub hex_tiling: bool,
    /// Per-material GPU vertex-shader foliage wind sway multiplier (`0.0` = rigid/static,
    /// default `0.0`; see [`Self::with_wind_sway`]).
    #[cfg(feature = "foliage-wind")]
    pub wind_sway: f32,
    /// Spectral glass dispersion strength (`KHR_materials_dispersion`: `20 / V_d`, default `0.0`
    /// = non-dispersive; see [`Self::with_dispersion`]).
    #[cfg(feature = "pbr-dispersion")]
    pub dispersion: f32,
    /// Optional dual-lobe anisotropic strand (Kajiya–Kay / Marschner) and grazing Charlie
    /// microfiber velvet parameters (default `None`; see [`Self::with_strand`]).
    #[cfg(feature = "pbr-strand")]
    pub strand: Option<StrandParams>,
    /// Optional physically-based Marschner / Chiang 2016 dual-specular (`R / TT / TRT`) hair
    /// shading parameters (default `None`; see [`Self::with_marschner_hair`]).
    pub marschner_hair: Option<MarschnerHairParams>,
    /// Optional physically-based Snell-refracted cornea, dilated pupil, radial iris stroma,
    /// caustic bowl, and wet sclera eye shading parameters (default `None`; see [`Self::with_eye`]).
    pub eye: Option<EyeParams>,
}

/// Alias for [`StandardMaterial`].
pub type Material = StandardMaterial;

/// Three.js `PhysicalMaterial` alias for [`StandardMaterial`], exposing [`Self::clearcoat_paint`],
/// [`Self::refractive_glass`], [`Self::diamond`], [`Self::velvet`], [`Self::tinted_glass`],
/// [`Self::brushed_metal`], and [`Self::soap_bubble`] presets alongside all [`StandardMaterial`]
/// builders.
pub type PhysicalMaterial = StandardMaterial;

/// Three.js `MeshPhysicalMaterial` alias for [`StandardMaterial`].
pub type MeshPhysicalMaterial = StandardMaterial;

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
            clearcoat: 0.0,
            clearcoat_roughness: 0.08,
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.5,
            sheen: 0.0,
            sheen_roughness: 0.5,
            sheen_color: [1.0, 1.0, 1.0],
            ao_map: None,
            ao_intensity: 1.0,
            alpha_cutoff: 0.0,
            alpha_to_coverage: false,
            alpha_mip_scale: 0.0,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: f32::INFINITY,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            iridescence: 0.0,
            iridescence_ior: 1.3,
            iridescence_thickness_range: [100.0, 400.0],
            shadow_catcher: false,
            translucency: 0.0,
            translucency_color: [1.0, 1.0, 1.0],
            detail_map: None,
            parallax: None,
            weathering: None,
            layer: None,
            wetness: 0.0,
            glint_strength: 0.0,
            glint_density: 64.0,
            hex_tiling: false,
            #[cfg(feature = "foliage-wind")]
            wind_sway: 0.0,
            #[cfg(feature = "pbr-dispersion")]
            dispersion: 0.0,
            #[cfg(feature = "pbr-strand")]
            strand: None,
            marschner_hair: None,
            eye: None,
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

    /// Preset: automotive metallic flake lacquer **Clearcoat Paint** (`metallic = 0.85`,
    /// `clearcoat = 1.0`) from an sRGB `0xRRGGBB` base tint, `base_roughness`, and `coat_roughness`.
    #[inline]
    pub fn clearcoat_paint(hex_srgb: u32, base_roughness: f32, coat_roughness: f32) -> Self {
        Self::new(
            srgb_to_linear(hex_rgb(hex_srgb)),
            0.85,
            base_roughness.clamp(0.04, 1.0),
        )
        .with_clearcoat(1.0, coat_roughness)
        .with_rim(0.35)
    }

    /// Preset: optical screen-space **Refractive Glass** (`transmission = 0.96`, `metallic = 0.0`,
    /// `thickness = 0.65`, `clearcoat = 0.35`) with dielectric `ior` and perceptual `roughness`.
    #[inline]
    pub fn refractive_glass(hex_srgb: u32, ior: f32, roughness: f32) -> Self {
        Self::dielectric_hex(hex_srgb, roughness.clamp(0.04, 1.0))
            .with_transmission(0.96, ior)
            .with_thickness(0.65)
            .with_clearcoat(0.35, 0.06)
            .with_rim(0.45)
    }

    /// Preset: high-dispersion **Diamond** dielectric (`ior = 2.42`, `transmission = 0.98`,
    /// `roughness = 0.04`, `clearcoat = 1.0`).
    #[inline]
    pub fn diamond() -> Self {
        Self::dielectric_hex(0xf6fbff, 0.04)
            .with_transmission(0.98, 2.42)
            .with_thickness(0.85)
            .with_clearcoat(1.0, 0.04)
            .with_rim(0.55)
    }

    /// Preset: retro-reflective **Velvet / Microfiber Cloth** (`metallic = 0.0`, `sheen = 1.0`,
    /// `sheen_roughness = 0.42`) from sRGB `base_hex` albedo and `sheen_hex` grazing highlights.
    #[inline]
    pub fn velvet(base_hex: u32, sheen_hex: u32, roughness: f32) -> Self {
        Self::dielectric_hex(base_hex, roughness.clamp(0.04, 1.0))
            .with_sheen(1.0, 0.42, sheen_hex)
            .with_rim(0.20)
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

    /// Configures a secondary dielectric clearcoat lacquer layer (`clearcoat` in `0.0..=1.0`,
    /// perceptual `roughness` clamped to `0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_clearcoat(mut self, clearcoat: f32, roughness: f32) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self.clearcoat_roughness = roughness.clamp(0.04, 1.0);
        self
    }

    /// Configures optical screen-space refractive `transmission` (`0.0..=1.0`) and dielectric
    /// index of refraction `ior` (`1.0..=2.5`).
    #[inline]
    #[must_use]
    pub const fn with_transmission(mut self, transmission: f32, ior: f32) -> Self {
        self.transmission = transmission.clamp(0.0, 1.0);
        self.ior = ior.clamp(1.0, 2.5);
        self
    }

    /// Sets the dielectric index of refraction (`1.0..=2.5`).
    #[inline]
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior.clamp(1.0, 2.5);
        self
    }

    /// Sets the refractive volume thickness (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = if thickness > 0.0 { thickness } else { 0.0 };
        self
    }

    /// Configures cloth/velvet grazing sheen from `sheen` (`0.0..=1.0`), `roughness`
    /// (`0.04..=1.0`), and an sRGB `0xRRGGBB` tint.
    #[inline]
    #[must_use]
    pub fn with_sheen(self, sheen: f32, roughness: f32, color_hex_srgb: u32) -> Self {
        self.with_sheen_linear(sheen, roughness, srgb_to_linear(hex_rgb(color_hex_srgb)))
    }

    /// Configures cloth/velvet grazing sheen from `sheen` (`0.0..=1.0`), `roughness`
    /// (`0.04..=1.0`), and an already-linear RGB tint.
    #[inline]
    #[must_use]
    pub const fn with_sheen_linear(
        mut self,
        sheen: f32,
        roughness: f32,
        color_linear: [f32; 3],
    ) -> Self {
        self.sheen = sheen.clamp(0.0, 1.0);
        self.sheen_roughness = roughness.clamp(0.04, 1.0);
        self.sheen_color = color_linear;
        self
    }

    /// Attaches a linear red-channel ambient occlusion texture (`srgb = false`).
    #[inline]
    #[must_use]
    pub const fn with_ao_map(mut self, tex: TextureId) -> Self {
        self.ao_map = Some(tex);
        self
    }

    /// Sets ambient occlusion attenuation strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_ao_intensity(mut self, intensity: f32) -> Self {
        self.ao_intensity = intensity.clamp(0.0, 1.0);
        self
    }

    /// Sets surface wetness / puddle saturation (`0.0..=1.0`, where `0.0` is dry and `1.0` is
    /// soaked; non-finite values clamp to `0.0`).
    ///
    /// Wetness darkens porous dielectric albedo, sharpens roughness toward mirror-smooth water,
    /// and boosts grazing Fresnel reflectance, pooling first in height, ambient-occlusion, and
    /// normal-map micro-cavities.
    #[inline]
    #[must_use]
    pub const fn with_wetness(mut self, wetness: f32) -> Self {
        self.wetness = if wetness >= 0.0 {
            if wetness <= 1.0 { wetness } else { 1.0 }
        } else {
            0.0
        };
        self
    }

    /// Sets the alpha-mask cutout threshold (`0.0..=1.0`; values `> 0.0` discard fragments with
    /// `alpha < cutoff` in opaque and shadow passes).
    #[inline]
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = cutoff.clamp(0.0, 1.0);
        self
    }

    /// Whether this material uses optical screen-space refractive transmission (`transmission > 1e-4`).
    #[inline]
    pub fn is_transmissive(&self) -> bool {
        self.transmission > 1e-4
    }

    /// Whether this material enables `AlphaMode::Mask` fragment cutout (`alpha_cutoff > 1e-4`).
    #[inline]
    pub fn is_alpha_masked(&self) -> bool {
        self.alpha_cutoff > 1e-4
    }

    /// Whether this material requires transparent sorting / non-opaque blending.
    #[inline]
    pub fn is_transparent(&self) -> bool {
        self.blend_mode != BlendMode::Opaque || self.opacity < 1.0
    }
}

/// Custom WGSL shader material (`THREE.ShaderMaterial` analogue) with up to 16 `vec4<f32>`
/// user uniform slots and up to 4 bound 2D textures.
///
/// A renderer with a colour hook recolours what `fs_main` returns, so the shader need not know about
/// it. Names that start with `color_hook`, `ColorHook` or `_relic` belong to the engine then.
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
    /// Orthographic shadow frustum half-extent in world units (`0.0` = auto-fit to scene bounds);
    /// see [`Self::with_shadow_extent`].
    pub shadow_extent: f32,
    /// Number of Cascaded Shadow Map slices (`1..=4`, default `1` = single orthographic shadow map).
    pub csm_cascades: u8,
    /// Maximum camera view distance covered by Cascaded Shadow Maps in world units (default `45.0`).
    pub csm_max_distance: f32,
    /// Amortized update cadence in frames for distant CSM cascades (`2` and `3`, clamped to
    /// `1..=16`, default `1` = update every frame).
    ///
    /// When set above `1`, cascades `0` and `1` still update every frame while cascades `2` and `3`
    /// reuse their cached shadow-atlas tiles and light matrices for up to `csm_far_cadence - 1`
    /// frames (staggered by cascade index) while the light direction and camera movement stay
    /// gentle, keeping full determinism.
    pub csm_far_cadence: u8,
    /// Optional physical light source radius in world units for opt-in PCSS contact-hardening
    /// soft shadows (`0.0` = disabled, zero extra cost).
    pub shadow_light_radius: f32,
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
            csm_cascades: 1,
            csm_max_distance: 45.0,
            csm_far_cadence: 1,
            shadow_light_radius: 0.0,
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
    ///
    /// The box is centred on the shadow casters' bounds, `extent` wide on each side across the
    /// light and twice that along it. A receiver past its far side is still shadowed by the
    /// casters inside the box above it; one beside the box is lit, so the box has to reach every
    /// receiver whose shadows should show.
    #[inline]
    #[must_use]
    pub const fn with_shadow_extent(mut self, extent: f32) -> Self {
        self.shadow_extent = if extent > 0.0 { extent } else { 0.0 };
        self
    }

    /// Sets the Cascaded Shadow Map cascade count (clamped to `1..=4`) and enables
    /// [`Self::cast_shadow`].
    #[inline]
    #[must_use]
    pub const fn with_cascades(mut self, count: u8) -> Self {
        self.cast_shadow = true;
        self.csm_cascades = if count < 1 {
            1
        } else if count > 4 {
            4
        } else {
            count
        };
        self
    }

    /// Sets the maximum camera distance covered by Cascaded Shadow Map splits (`>= 1.0` world units).
    #[inline]
    #[must_use]
    pub const fn with_csm_max_distance(mut self, max_distance: f32) -> Self {
        self.csm_max_distance = if max_distance > 1.0 {
            max_distance
        } else {
            1.0
        };
        self
    }

    /// Enables Cascaded Shadow Maps with `cascades` slices (clamped to `1..=4`), `max_distance`
    /// camera coverage (`>= 1.0`), and `cast_shadow = true`.
    #[inline]
    #[must_use]
    pub const fn with_csm(self, cascades: u8, max_distance: f32) -> Self {
        self.with_cascades(cascades)
            .with_csm_max_distance(max_distance)
    }

    /// Sets the amortized update cadence in frames (`1..=16`, default `1` = every frame) for
    /// distant Cascaded Shadow Map slices (`2` and `3`).
    #[inline]
    #[must_use]
    pub const fn with_csm_far_cadence(mut self, frames: u8) -> Self {
        self.csm_far_cadence = if frames < 1 {
            1
        } else if frames > 16 {
            16
        } else {
            frames
        };
        self
    }

    /// Sets the opt-in PCSS contact-hardening light radius in world units (`0.0` disables PCSS
    /// blocker search with zero extra shader cost).
    #[inline]
    #[must_use]
    pub const fn with_shadow_light_radius(mut self, radius: f32) -> Self {
        self.shadow_light_radius = if radius > 0.0 { radius } else { 0.0 };
        self
    }
}

/// Omnidirectional point light with smooth finite-range attenuation and optional single-tile
/// octahedral shadow casting.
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
    /// Whether this point light casts single-tile omnidirectional octahedral shadows into the
    /// shadow atlas.
    pub cast_shadow: bool,
    /// Depth comparison bias preventing omnidirectional shadow acne (default `0.003`).
    pub shadow_bias: f32,
    /// Optional physical light source radius in world units for opt-in PCSS contact-hardening
    /// soft shadows (`0.0` = disabled, zero extra cost).
    pub shadow_light_radius: f32,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`WorldOrigin::ZERO`], zero cost when zero).
    pub world_origin: WorldOrigin,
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
            cast_shadow: false,
            shadow_bias: 0.003,
            shadow_light_radius: 0.0,
            world_origin: WorldOrigin::ZERO,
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

    /// Enables or disables 6-face omnidirectional PCF shadow casting.
    #[inline]
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Sets the omnidirectional shadow depth comparison bias (default `0.003`).
    #[inline]
    #[must_use]
    pub const fn with_shadow_bias(mut self, shadow_bias: f32) -> Self {
        self.shadow_bias = shadow_bias;
        self
    }

    /// Sets the opt-in PCSS contact-hardening light radius in world units (`0.0` disables PCSS
    /// blocker search with zero extra shader cost).
    #[inline]
    #[must_use]
    pub const fn with_shadow_light_radius(mut self, radius: f32) -> Self {
        self.shadow_light_radius = if radius > 0.0 { radius } else { 0.0 };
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
    /// Optional physical light source radius in world units for opt-in PCSS contact-hardening
    /// soft shadows (`0.0` = disabled, zero extra cost).
    pub shadow_light_radius: f32,
    /// Optional projected gobo / cookie texture (`None` by default), sampled in the spotlight's
    /// perspective frustum UV space (`[0.0, 1.0]²`) to modulate beam color and intensity
    /// (`rgb * a`).
    pub gobo: Option<TextureId>,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`WorldOrigin::ZERO`], zero cost when zero).
    pub world_origin: WorldOrigin,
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
            shadow_light_radius: 0.0,
            gobo: None,
            world_origin: WorldOrigin::ZERO,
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

    /// Sets the opt-in PCSS contact-hardening light radius in world units (`0.0` disables PCSS
    /// blocker search with zero extra shader cost).
    #[inline]
    #[must_use]
    pub const fn with_shadow_light_radius(mut self, radius: f32) -> Self {
        self.shadow_light_radius = if radius > 0.0 { radius } else { 0.0 };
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

    /// Attaches a projected gobo / cookie texture sampled across the spotlight's cone frustum
    /// (`rgb * a`).
    #[inline]
    #[must_use]
    pub const fn with_gobo(mut self, texture: TextureId) -> Self {
        self.gobo = Some(texture);
        self
    }

    /// Clears any projected gobo / cookie texture (`gobo = None`).
    #[inline]
    #[must_use]
    pub const fn without_gobo(mut self) -> Self {
        self.gobo = None;
        self
    }

    /// Builds the world-to-clip perspective view-projection matrix spanning `2 * outer_angle`
    /// (`aspect = 1.0`, clip depth `0.0..=1.0`) from `near` to `range.max(1.0)`.
    pub fn projection_matrix(&self, near: f32) -> Mat4 {
        let dir = self.direction.normalize_or(Vec3::NEG_Y);
        let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let safe_near = near.max(0.05);
        let safe_far = self.range.max(1.0).max(safe_near + 0.1);
        let fov = (self.outer_angle * 2.0).clamp(0.05, 3.0);
        directx::perspective(fov, 1.0, safe_near, safe_far)
            * look_at_mat4(self.position, self.position + dir, up)
    }

    /// Projects `world_pos` into normalized `[0.0, 1.0]²` spotlight gobo UV coordinates, returning
    /// `None` when `world_pos` lies behind [`Self::position`] or outside the frustum square.
    pub fn project_uv(&self, world_pos: Vec3) -> Option<[f32; 2]> {
        let clip = self.projection_matrix(0.05) * world_pos.extend(1.0);
        if !clip.is_finite() || clip.w <= 1e-5 {
            return None;
        }
        let inv_w = 1.0 / clip.w;
        let u = (clip.x * inv_w) * 0.5 + 0.5;
        let v = 0.5 - (clip.y * inv_w) * 0.5;
        ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some([u, v])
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
    /// Whether the fog takes the baked light of the scene's [`crate::IrradianceVolume`]
    /// (`false` by default). See [`Self::with_probe_light`].
    pub probe_light: bool,
}

impl Fog {
    /// Creates linear distance fog from an sRGB `0xRRGGBB` hex color and `[near, far]` range.
    pub fn new(hex_srgb: u32, near: f32, far: f32) -> Self {
        Self {
            color: srgb_to_linear(hex_rgb(hex_srgb)),
            near,
            far,
            probe_light: false,
        }
    }

    /// Creates linear distance fog from an already-linear RGB triple.
    pub const fn from_linear(color: [f32; 3], near: f32, far: f32) -> Self {
        Self {
            color,
            near,
            far,
            probe_light: false,
        }
    }

    /// Lets the fog take the baked light of the scene's [`crate::IrradianceVolume`].
    ///
    /// When enabled, the fog over a mesh, sprite, point, line or reflector is [`Self::color`]
    /// multiplied by the light of the probes at that surface, averaged over all directions
    /// ([`crate::IrradianceVolume::sample_ambient`]): fog in a dark corner is dark and fog beside
    /// a coloured wall takes its colour. Probe light of `1.0` shows the fog in its own colour.
    /// Without a volume on the scene the fog is unchanged. A custom shader material draws its
    /// own fog: one written against the renderer's prelude reads this colour from
    /// `relic_fog_color(world_pos)`.
    #[must_use]
    pub const fn with_probe_light(mut self, probe_light: bool) -> Self {
        self.probe_light = probe_light;
        self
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

    #[test]
    fn physical_material_presets_alpha_cutoff_csm_and_point_shadow_builders_work() {
        let ao_tex = TextureId::from_raw(7);
        let paint: MeshPhysicalMaterial = PhysicalMaterial::clearcoat_paint(0xd41c2c, 0.24, 0.05)
            .with_ao_map(ao_tex)
            .with_ao_intensity(0.85)
            .with_alpha_cutoff(0.45);
        assert!((paint.clearcoat - 1.0).abs() < 1e-6);
        assert!((paint.clearcoat_roughness - 0.05).abs() < 1e-6);
        assert_eq!(paint.ao_map, Some(ao_tex));
        assert!((paint.ao_intensity - 0.85).abs() < 1e-6);
        assert!(paint.is_alpha_masked());
        assert!(!paint.is_transmissive());
        assert!(!paint.is_transparent());

        let glass = PhysicalMaterial::refractive_glass(0xd8f3ff, 1.52, 0.05);
        assert!(glass.is_transmissive());
        assert!(!glass.is_alpha_masked());
        assert!((glass.transmission - 0.96).abs() < 1e-6);
        assert!((glass.ior - 1.52).abs() < 1e-6);
        assert!((glass.thickness - 0.65).abs() < 1e-6);
        assert!((glass.clearcoat - 0.35).abs() < 1e-6);

        let diamond = PhysicalMaterial::diamond();
        assert!(diamond.is_transmissive());
        assert!((diamond.ior - 2.42).abs() < 1e-6);
        assert!((diamond.transmission - 0.98).abs() < 1e-6);
        assert!((diamond.roughness - 0.04).abs() < 1e-6);
        assert!((diamond.clearcoat - 1.0).abs() < 1e-6);

        let velvet = PhysicalMaterial::velvet(0x3a0f2e, 0xff9ad5, 0.72);
        assert!((velvet.sheen - 1.0).abs() < 1e-6);
        assert!((velvet.sheen_roughness - 0.42).abs() < 1e-6);
        assert!(velvet.sheen_color[0] > velvet.sheen_color[1]);

        let custom = PhysicalMaterial::from_hex(0xffffff)
            .with_ior(9.0)
            .with_thickness(-2.0);
        assert!((custom.ior - 2.5).abs() < 1e-6);
        assert!(custom.thickness.abs() < 1e-6);

        let csm_sun = DirectionalLight::default().with_csm(9, 80.0);
        assert!(csm_sun.cast_shadow);
        assert_eq!(csm_sun.csm_cascades, 4);
        assert!((csm_sun.csm_max_distance - 80.0).abs() < 1e-6);

        let min_csm = DirectionalLight::default().with_cascades(0);
        assert_eq!(min_csm.csm_cascades, 1);

        let pt_shadow = PointLight::new(Vec3::Y, 0xffe4b5, 8.0, 18.0)
            .with_cast_shadow(true)
            .with_shadow_bias(0.0045);
        assert!(pt_shadow.cast_shadow);
        assert!((pt_shadow.shadow_bias - 0.0045).abs() < 1e-6);
    }

    #[test]
    fn spot_gobo_projection_and_material_wetness_builders_clamp_and_project() {
        let gobo_tex = TextureId::from_raw(42);
        let spot = SpotLight::look_at(
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::ZERO,
            0xffffff,
            10.0,
            16.0,
            0.5,
        );
        assert_eq!(spot.gobo, None);
        let with_gobo = spot.with_gobo(gobo_tex);
        assert_eq!(with_gobo.gobo, Some(gobo_tex));
        assert_eq!(with_gobo.without_gobo().gobo, None);

        let center_uv = with_gobo
            .project_uv(Vec3::ZERO)
            .expect("beam center inside frustum");
        assert!((center_uv[0] - 0.5).abs() < 1e-5);
        assert!((center_uv[1] - 0.5).abs() < 1e-5);
        assert!(
            with_gobo.project_uv(Vec3::new(0.0, 5.0, 0.0)).is_none(),
            "point behind spotlight must not project"
        );
        assert!(
            with_gobo.project_uv(Vec3::new(20.0, 0.0, 0.0)).is_none(),
            "point outside cone frustum must not project"
        );

        let dry = StandardMaterial::default();
        assert_eq!(dry.wetness, 0.0);
        assert!((dry.with_wetness(0.65).wetness - 0.65).abs() < 1e-6);
        assert_eq!(dry.with_wetness(-0.5).wetness, 0.0);
        assert_eq!(dry.with_wetness(2.5).wetness, 1.0);
        assert_eq!(dry.with_wetness(f32::NAN).wetness, 0.0);
    }
}
