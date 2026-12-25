//! Instanced, depth-tested 3D mesh pass with multi-light Cook-Torrance GGX metallic/roughness
//! PBR shading, 9-tap PCF 2D shadow-atlas filtering, 4-slot material textures (albedo, tangent
//! normal, roughness, emissive), studio environment reflection, alpha/additive blending, and
//! linear distance fog ([`InstancedMeshPass`]).
//!
//! Bind any [`MeshData`] ([`relic_core::box_mesh`], [`relic_core::sphere_mesh`],
//! [`relic_core::plane_mesh`], or custom geometry) and draw thousands of [`InstanceData`]
//! transforms — each with its own [`Material`] (`metallic`, `roughness`, `emissive`, `rim`),
//! opacity, normal-map scale, UV transform, and shadow-receiving toggle — in a single instanced
//! draw call.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use relic_core::{Camera, MeshData, Transform};
pub use relic_core::{Material, StandardMaterial};
use wgpu::util::DeviceExt;

use crate::context::TargetFormats;
use crate::ibl::IblEnvironment;
use crate::irradiance_volume::{LitFrameBindings, SpotGoboBinding};
use crate::shadow::{GpuShadowSlot, MAX_SHADOW_MAPS, SHADOW_ATLAS_SIZE};
use crate::texture::{DefaultTextures, GpuFilterMode, GpuTexture2D};

/// Maximum number of simultaneous dynamic lights evaluated per fragment in [`InstancedMeshPass`]
/// and [`crate::SkinnedMeshPass`].
pub const MAX_LIGHTS: usize = 128;

mod vertex;
pub use vertex::{F16_MAX, decode_f16, decode_oct_snorm16, encode_f16, encode_oct_snorm16};
pub(crate) use vertex::{GpuVertex, VERTEX_ATTRS};

mod indirect;
mod light;
use indirect::instance_buffer_usages;
pub use light::{GpuLight, GpuSpotGobo, MAX_SPOT_GOBOS};
pub(crate) use light::{SPOT_GOBO_BINDING, SPOT_GOBO_SAMPLER_BINDING};

/// Multi-light, shadow-aware scene lighting configuration uploaded via
/// [`InstancedMeshPass::upload_lit`].
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLighting {
    /// **Linear** RGB tint of the base ambient studio fill.
    pub ambient_color: [f32; 3],
    /// Base ambient studio fill multiplier.
    pub ambient_intensity: f32,
    /// Analytic studio IBL reflection intensity (`1.0` = standard studio reflection).
    pub environment_intensity: f32,
    /// Counter-fill & grazing Fresnel rim base intensity (`0.45` in standard studio lighting).
    pub rim_intensity: f32,
    /// Decoupled studio counter-fill & Fresnel rim multiplier (`1.0` = default, `0.0` disables
    /// built-in studio fill/rim independently of [`Self::environment_intensity`]).
    pub studio_fill_intensity: f32,
    /// Enables Turquin multi-scattering GGX energy compensation (default `true`).
    pub multi_scattering_ggx: bool,
    /// Optional box-face UV edge bevel highlight (`0.0` for smooth meshes).
    pub bevel: f32,
    /// **Linear** RGB distance fog color.
    pub fog_color: [f32; 3],
    /// Distance from camera where fog starts.
    pub fog_near: f32,
    /// Distance from camera where fog reaches 100% (`fog_far <= fog_near` disables fog).
    pub fog_far: f32,
    /// Active dynamic lights (up to [`MAX_LIGHTS`]; excess lights are truncated on upload).
    pub lights: Vec<GpuLight>,
    /// Shadow-atlas tile transforms and receiver biases for up to [`MAX_SHADOW_MAPS`] casters.
    pub shadows: [GpuShadowSlot; MAX_SHADOW_MAPS],
    /// Per-slot PCSS blocker-search / penumbra UV radii (`0.0` = standard 9-tap PCF with zero
    /// extra shader cost).
    pub shadow_light_radii: [f32; MAX_SHADOW_MAPS],
    /// Number of active shadow slots in [`Self::shadows`] (`0..=MAX_SHADOW_MAPS as u32`).
    pub shadow_count: u32,
    /// Pixel side length of the bound [`crate::ShadowAtlas`] (used for 3×3 PCF texel pitch).
    pub shadow_atlas_size: f32,
    /// When `true`, outputs raw linear HDR radiance without the built-in AgX tone mapping
    /// (intended for rendering into [`crate::EffectComposer`]'s `Rgba16Float` HDR target).
    pub hdr_output: bool,
    /// Linear exposure multiplier applied before the built-in AgX tone mapping when
    /// [`Self::hdr_output`] is `false` (default `1.0`).
    pub(crate) direct_exposure: f32,
    /// Split-sum Image-Based Lighting multiplier when an [`IblEnvironment`] is bound via
    /// [`InstancedMeshPass::upload_lit_ibl`] (`0.0` falls back to [`Self::environment_intensity`]
    /// when an [`IblEnvironment`] is supplied, or analytic `studio_env` when none is bound).
    pub ibl_intensity: f32,
    /// World-space `+Y` rotation (in radians) applied to bound [`IblEnvironment`] lookups.
    pub ibl_rotation_yaw: f32,
    /// View-space split distances `[split_0, split_1, split_2, split_3]` produced by
    /// [`crate::csm_directional_matrices`].
    pub csm_splits: [f32; 4],
    /// Projected spotlight gobo / cookie frusta and tile bounds (`0..MAX_SPOT_GOBOS`).
    pub gobos: [GpuSpotGobo; MAX_SPOT_GOBOS],
    /// Per-light index into [`Self::gobos`] (`-1` when the light has no projected gobo).
    pub light_gobo_slots: [i32; MAX_LIGHTS],
    /// Global wind field driving GPU vertex-shader foliage sway.
    #[cfg(feature = "foliage-wind")]
    pub wind: relic_core::WindConfig,
    /// Animation time in seconds for GPU vertex-shader foliage wind.
    #[cfg(feature = "foliage-wind")]
    pub wind_time: f32,
}

impl Default for SceneLighting {
    fn default() -> Self {
        Self::from_legacy(&Lighting::default())
    }
}

impl SceneLighting {
    /// Converts a single-sun legacy [`Lighting`] descriptor into an equivalent [`SceneLighting`]
    /// with zero active shadow maps.
    pub fn from_legacy(lighting: &Lighting) -> Self {
        Self {
            ambient_color: lighting.ambient_color,
            ambient_intensity: lighting.ambient,
            environment_intensity: lighting.specular,
            rim_intensity: lighting.rim_light,
            studio_fill_intensity: 1.0,
            multi_scattering_ggx: true,
            bevel: lighting.bevel,
            fog_color: lighting.fog_color,
            fog_near: lighting.fog_near,
            fog_far: lighting.fog_far,
            lights: vec![GpuLight::directional(
                lighting.sun_dir,
                lighting.sun_color,
                lighting.diffuse,
            )],
            shadows: [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS],
            shadow_light_radii: [0.0; MAX_SHADOW_MAPS],
            shadow_count: 0,
            shadow_atlas_size: SHADOW_ATLAS_SIZE as f32,
            hdr_output: false,
            direct_exposure: 1.0,
            ibl_intensity: 0.0,
            ibl_rotation_yaw: 0.0,
            csm_splits: [0.0; 4],
            gobos: [GpuSpotGobo::zeroed(); MAX_SPOT_GOBOS],
            light_gobo_slots: [-1; MAX_LIGHTS],
            #[cfg(feature = "foliage-wind")]
            wind: relic_core::WindConfig::default(),
            #[cfg(feature = "foliage-wind")]
            wind_time: 0.0,
        }
    }

    /// Sets the decoupled studio counter-fill and Fresnel rim multiplier (`1.0` = default, `0.0`
    /// disables built-in studio fill/rim).
    #[inline]
    #[must_use]
    pub const fn with_studio_fill_intensity(mut self, intensity: f32) -> Self {
        self.studio_fill_intensity = if intensity > 0.0 { intensity } else { 0.0 };
        self
    }

    /// Enables or disables Turquin multi-scattering GGX energy compensation (default `true`).
    #[inline]
    #[must_use]
    pub const fn with_multi_scattering_ggx(mut self, enabled: bool) -> Self {
        self.multi_scattering_ggx = enabled;
        self
    }

    /// Assigns `gobo` to `gobo_slot` (`0..MAX_SPOT_GOBOS`) and links `light_index` (`0..MAX_LIGHTS`)
    /// to sample it.
    #[inline]
    #[must_use]
    pub const fn with_spot_gobo(
        mut self,
        light_index: usize,
        gobo_slot: usize,
        gobo: GpuSpotGobo,
    ) -> Self {
        if light_index < MAX_LIGHTS && gobo_slot < MAX_SPOT_GOBOS {
            self.gobos[gobo_slot] = gobo;
            self.light_gobo_slots[light_index] = gobo_slot as i32;
        }
        self
    }

    /// Enables or disables raw linear HDR radiance output (default `false`).
    #[inline]
    #[must_use]
    pub const fn with_hdr_output(mut self, hdr_output: bool) -> Self {
        self.hdr_output = hdr_output;
        self
    }

    /// Configures Image-Based Lighting `intensity` and `+Y` `rotation_yaw` (in radians).
    #[inline]
    #[must_use]
    pub const fn with_ibl(mut self, intensity: f32, rotation_yaw: f32) -> Self {
        self.ibl_intensity = intensity;
        self.ibl_rotation_yaw = rotation_yaw;
        self
    }

    /// Stores Cascaded Shadow Map split distances `[split_0, split_1, split_2, split_3]`.
    #[inline]
    #[must_use]
    pub const fn with_csm_splits(mut self, csm_splits: [f32; 4]) -> Self {
        self.csm_splits = csm_splits;
        self
    }

    /// Configures the global wind field and animation time (seconds) for GPU foliage wind.
    #[cfg(feature = "foliage-wind")]
    #[inline]
    #[must_use]
    pub const fn with_wind(mut self, wind: relic_core::WindConfig, time: f32) -> Self {
        self.wind = wind;
        self.wind_time = time;
        self
    }
}

/// One instanced 3D mesh draw record (192 bytes = `12 × 16` B, 16-byte aligned for the GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct InstanceData {
    /// `xyz` world position; `w < 0` draws flat unlit color, `w >= 0` is emissive self-illumination.
    pub pos_emissive: [f32; 4],
    /// `xyz` per-axis scale applied to the mesh's local vertices; `w` packs fog participation and
    /// surface wetness (`1.0 + wetness` when fogged, `-wetness` when unfogged; default `1.0`).
    pub scale_fog: [f32; 4],
    /// Unit rotation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// **Linear** RGB base color in `xyz`; `w` = `metallic` (`0.0..=1.0`).
    pub color_metallic: [f32; 4],
    /// `x` = `roughness` (`0.04..=1.0`), `y` = `rim` (`0.0..=2.0`),
    /// `z` = `opacity` (`0.0..=1.0`, default `1.0`),
    /// `w` = `normal_scale` (default `0.0` when untextured).
    pub material_params: [f32; 4],
    /// UV transform `[uv_scale_x, uv_scale_y, uv_offset_x, uv_offset_y]` (default `[1.0, 1.0, 0.0, 0.0]`).
    pub uv_transform: [f32; 4],
    /// `x` = `receive_shadow` (`1.0` default, `0.0` disabled, `2.0` = shadow catcher that draws
    /// only the shadows it receives),
    /// `y` = `ao_intensity` (`0.0..=1.0`, default `1.0`),
    /// `z` = `alpha_cutoff` (`0.0` = disabled, `> 0.0` discards `alpha < alpha_cutoff`),
    /// `w` = `thickness` (refraction ray-march offset thickness `>= 0.0`, default `0.5`).
    pub shadow_flags: [f32; 4],
    /// Physical dielectric / coat parameters `[clearcoat, clearcoat_roughness, transmission, ior]`
    /// (default `[0.0, 0.08, 0.0, 1.5]`).
    pub physical_params: [f32; 4],
    /// Cloth / velvet sheen parameters `[sheen_r * sheen, sheen_g * sheen, sheen_b * sheen, sheen_roughness]`
    /// (default `[0.0, 0.0, 0.0, 0.5]`).
    pub sheen_params: [f32; 4],
    /// `xyz` = Beer–Lambert absorption coefficient per world unit of the transmissive volume
    /// (`0.0` = clear), `w` = thin-film `iridescence` strength (`0.0..=1.0`). Default all zero.
    pub volume_iridescence: [f32; 4],
    /// `xy` = `anisotropy × (cos, sin)` of the anisotropy rotation (zero = isotropic),
    /// `z` = thin-film index of refraction, `w` = thin-film thickness in nanometres
    /// (default `[0.0, 0.0, 1.3, 400.0]`).
    pub aniso_film: [f32; 4],
    /// Lightmap UV transform `[scale_u, scale_v, offset_u, offset_v]` (default `[1.0, 1.0, 0.0, 0.0]`).
    pub lightmap_transform: [f32; 4],
}

impl InstanceData {
    /// An instance at `position` with non-uniform `scale`, `rotation`, and **linear** RGB color
    /// (defaulting to a balanced satin finish: `metallic = 0.1`, `roughness = 0.38`,
    /// `opacity = 1.0`, `normal_scale = 0.0`, `receive_shadow = true`, `ior = 1.5`).
    #[inline]
    pub fn new(position: Vec3, scale: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self {
            pos_emissive: [position.x, position.y, position.z, 0.0],
            scale_fog: [scale.x, scale.y, scale.z, 1.0],
            rotation: rotation.to_array(),
            color_metallic: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 0.1],
            material_params: [0.38, 0.25, 1.0, 0.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            shadow_flags: [1.0, 1.0, 0.0, 0.5],
            physical_params: [0.0, 0.08, 0.0, 1.5],
            sheen_params: [0.0, 0.0, 0.0, 0.5],
            volume_iridescence: [0.0; 4],
            aniso_film: [0.0, 0.0, 1.3, 400.0],
            lightmap_transform: [1.0, 1.0, 0.0, 0.0],
        }
    }

    /// Builds an instance directly from a [`Transform`].
    #[inline]
    pub fn from_transform(transform: Transform, linear_rgb: [f32; 3]) -> Self {
        Self::new(
            transform.position,
            transform.scale,
            transform.rotation,
            linear_rgb,
        )
    }

    /// Decomposes a world `Mat4` (such as [`relic_core::SceneGraph::world_matrix`]) into an instance.
    #[inline]
    pub fn from_matrix(world: Mat4, linear_rgb: [f32; 3]) -> Self {
        let (scale, rotation, position) = world.to_scale_rotation_translation();
        Self::new(position, scale, rotation, linear_rgb)
    }

    /// Convenience for a unit-box [`InstancedMeshPass::boxes`] pass: a box of `size` at `center`.
    #[inline]
    pub fn box_at(center: Vec3, size: Vec3, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, size, rotation, linear_rgb)
    }

    /// Convenience for a unit-box [`InstancedMeshPass::boxes`] pass: a cube of edge `size`.
    #[inline]
    pub fn cube(center: Vec3, size: f32, rotation: Quat, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, Vec3::splat(size), rotation, linear_rgb)
    }

    /// Convenience for a unit-radius [`InstancedMeshPass::spheres`] pass: a sphere of `radius`.
    #[inline]
    pub fn sphere(center: Vec3, radius: f32, linear_rgb: [f32; 3]) -> Self {
        Self::new(center, Vec3::splat(radius), Quat::IDENTITY, linear_rgb)
    }

    /// Applies a complete [`Material`] (`color`, `metallic`, `roughness`, `emissive`, `rim`,
    /// `wetness`).
    #[inline]
    #[must_use]
    pub fn with_material(mut self, material: Material) -> Self {
        self.color_metallic = [
            material.color[0],
            material.color[1],
            material.color[2],
            material.metallic.clamp(0.0, 1.0),
        ];
        self.material_params[0] = material.roughness.clamp(0.04, 1.0);
        self.material_params[1] = material.rim.clamp(0.0, 2.0);
        self.pos_emissive[3] = material.emissive.max(0.0);
        self.with_wetness(material.wetness)
    }

    /// Sets the metallic factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        self.color_metallic[3] = metallic.clamp(0.0, 1.0);
        self
    }

    /// Sets perceptual roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.material_params[0] = roughness.clamp(0.04, 1.0);
        self
    }

    /// Sets grazing-angle rim intensity (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub fn with_rim(mut self, rim: f32) -> Self {
        self.material_params[1] = rim.clamp(0.0, 2.0);
        self
    }

    /// Sets surface opacity (`0.0..=1.0`, multiplied with the albedo texture's alpha channel).
    #[inline]
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.material_params[2] = opacity.clamp(0.0, 1.0);
        self
    }

    /// Sets tangent-space normal-map perturbation strength (`0.0` disables normal mapping).
    #[inline]
    #[must_use]
    pub fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        self.material_params[3] = normal_scale;
        self
    }

    /// Sets UV tiling `scale` and translation `offset` (`uv = vertex_uv * scale + offset`).
    #[inline]
    #[must_use]
    pub fn with_uv_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.uv_transform = [scale[0], scale[1], offset[0], offset[1]];
        self
    }

    /// Controls whether this instance receives PCF shadows from shadow-casting lights.
    #[inline]
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        let fade = instance_ext::decode_lod_fade(self.shadow_flags[0]);
        let mode = if receive_shadow { 1.0 } else { 0.0 };
        self.shadow_flags[0] = instance_ext::pack_shadow_mode_and_lod_fade(mode, fade);
        self
    }

    /// Configures a secondary dielectric lacquer clearcoat layer (`clearcoat` in `0.0..=1.0`,
    /// `clearcoat_roughness` in `0.04..=1.0`, `F0 = 0.04`).
    #[inline]
    #[must_use]
    pub fn with_clearcoat(mut self, clearcoat: f32, clearcoat_roughness: f32) -> Self {
        self.physical_params[0] = clearcoat.clamp(0.0, 1.0);
        self.physical_params[1] = clearcoat_roughness.clamp(0.04, 1.0);
        self
    }

    /// Configures screen-space optical refractive transmission (`transmission` in `0.0..=1.0`,
    /// `ior` in `1.0..=2.5`, and world refraction `thickness >= 0.0`). Ends any
    /// [`Self::with_translucency`].
    #[inline]
    #[must_use]
    pub fn with_transmission(mut self, transmission: f32, ior: f32, thickness: f32) -> Self {
        self.clear_translucency();
        #[cfg(feature = "pbr-dispersion")]
        {
            let (_, dispersion) =
                instance_ext::unpack_transmission_and_dispersion(self.physical_params[2]);
            self.physical_params[2] =
                instance_ext::pack_transmission_and_dispersion(transmission, dispersion);
        }
        #[cfg(not(feature = "pbr-dispersion"))]
        {
            self.physical_params[2] = transmission.clamp(0.0, 1.0);
        }
        self.physical_params[3] = ior.clamp(1.0, 2.5);
        self.shadow_flags[3] = thickness.max(0.0);
        self
    }

    /// Sets the dielectric index of refraction (`1.0..=2.5`, default `1.5` → `F0 = 0.04`).
    #[inline]
    #[must_use]
    pub fn with_ior(mut self, ior: f32) -> Self {
        self.physical_params[3] = ior.clamp(1.0, 2.5);
        self
    }

    /// Sets the world-space refraction ray thickness (`>= 0.0`). Ends any
    /// [`Self::with_translucency`].
    #[inline]
    #[must_use]
    pub fn with_thickness(mut self, thickness: f32) -> Self {
        self.clear_translucency();
        self.shadow_flags[3] = thickness.max(0.0);
        self
    }

    /// Configures Charlie / Estevez grazing cloth sheen (`sheen` in `0.0..=1.0`,
    /// `sheen_roughness` in `0.04..=1.0`, and **linear** RGB `sheen_color`).
    #[inline]
    #[must_use]
    pub fn with_sheen(mut self, sheen: f32, sheen_roughness: f32, linear_rgb: [f32; 3]) -> Self {
        let s = sheen.clamp(0.0, 1.0);
        self.sheen_params = [
            linear_rgb[0].max(0.0) * s,
            linear_rgb[1].max(0.0) * s,
            linear_rgb[2].max(0.0) * s,
            sheen_roughness.clamp(0.04, 1.0),
        ];
        self
    }

    /// Sets the red-channel ambient occlusion map blend strength (`0.0..=1.0`, default `1.0`),
    /// preserving any stochastic glint settings packed into the same slot.
    #[inline]
    #[must_use]
    pub fn with_ao_intensity(mut self, ao_intensity: f32) -> Self {
        let (_, strength, density) = instance_ext::unpack_ao_and_glints(self.shadow_flags[1]);
        self.shadow_flags[1] = instance_ext::pack_ao_and_glints(ao_intensity, strength, density);
        self
    }

    /// Sets the alpha-mask cutout threshold (`0.0` disables discard; `> 0.0` discards fragments
    /// with `alpha < alpha_cutoff`).
    #[inline]
    #[must_use]
    pub fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.shadow_flags[2] = alpha_cutoff.clamp(0.0, 1.0);
        self
    }

    /// Draws flat unlit at full base color.
    #[inline]
    #[must_use]
    pub fn emissive(mut self) -> Self {
        self.pos_emissive[3] = -1.0;
        self
    }

    /// Adds self-illumination / glow boost (`0` = none). Ignored if flat [`Self::emissive`].
    #[inline]
    #[must_use]
    pub fn with_glow(mut self, glow: f32) -> Self {
        if self.pos_emissive[3] >= 0.0 {
            self.pos_emissive[3] = glow.max(0.0);
        }
        self
    }

    /// Sets surface wetness / puddle saturation (`0.0..=1.0`, preserving fog participation).
    #[inline]
    #[must_use]
    pub fn with_wetness(mut self, wetness: f32) -> Self {
        let w = if wetness.is_finite() {
            wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fogged = self.scale_fog[3] >= 0.5;
        self.scale_fog[3] = if fogged {
            1.0 + w
        } else if w > 0.0 {
            -w
        } else {
            0.0
        };
        self
    }

    /// Decoded surface wetness (`0.0..=1.0`) packed in [`Self::scale_fog`].
    #[inline]
    pub fn wetness(&self) -> f32 {
        let raw = self.scale_fog[3];
        if raw >= 0.5 {
            (raw - 1.0).clamp(0.0, 1.0)
        } else {
            (-raw).clamp(0.0, 1.0)
        }
    }

    /// Excludes this instance from distance fog (preserving [`Self::wetness`]).
    #[inline]
    #[must_use]
    pub fn unfogged(mut self) -> Self {
        let w = self.wetness();
        self.scale_fog[3] = if w > 0.0 { -w } else { 0.0 };
        self
    }

    /// World position of the instance origin.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_emissive[0],
            self.pos_emissive[1],
            self.pos_emissive[2],
        )
    }
}

/// Scene-wide key light, studio reflection intensity, optional face-edge bevel, and linear fog
/// for an [`InstancedMeshPass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lighting {
    /// Direction *towards* the primary key light (normalized in the shader).
    pub sun_dir: Vec3,
    /// **Linear** RGB tint of the primary key light (`[1.0, 1.0, 1.0]` = neutral white).
    pub sun_color: [f32; 3],
    /// Ambient / studio fill intensity.
    pub ambient: f32,
    /// **Linear** RGB tint of the ambient hemisphere fill (`[1.0, 1.0, 1.0]` = neutral white).
    pub ambient_color: [f32; 3],
    /// Key light radiance multiplier.
    pub diffuse: f32,
    /// Studio reflection & GGX specular intensity multiplier (`1.0` = standard PBR studio).
    pub specular: f32,
    /// Cool rim / counter-fill light intensity (`0.0` disables counter-fill).
    pub rim_light: f32,
    /// Face-UV edge bevel highlight (`0.0` for smooth spheres/planes; `0.06..0.2` for beveled boxes).
    pub bevel: f32,
    /// **Linear** fog color (usually matches the target clear color).
    pub fog_color: [f32; 3],
    /// Distance from the camera where fog begins.
    pub fog_near: f32,
    /// Distance where fog reaches 100%; `fog_far <= fog_near` disables fog.
    pub fog_far: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.45, 0.78, 0.72),
            sun_color: [1.0, 1.0, 1.0],
            ambient: 0.36,
            ambient_color: [1.0, 1.0, 1.0],
            diffuse: 1.15,
            specular: 1.0,
            rim_light: 0.42,
            bevel: 0.0,
            fog_color: [0.0, 0.0, 0.0],
            fog_near: 0.0,
            fog_far: 0.0,
        }
    }
}

mod uniforms;
pub(crate) use uniforms::MeshUniforms;

pub(crate) mod depth_wgsl;
#[cfg(feature = "pbr-dispersion")]
pub(crate) mod dispersion_wgsl;
pub(crate) mod glint_wgsl;
pub(crate) mod instance_ext;
pub(crate) mod lean_wgsl;
pub(crate) mod lighting_ext_wgsl;
pub(crate) mod lightmap_uv;
pub(crate) mod lightmap_wgsl;
#[cfg(any(feature = "xr", test))]
pub(crate) mod multiview_wgsl;
pub(crate) mod physical_wgsl;
mod pipeline_key;
mod retained;
pub(crate) mod shadow_wgsl;
mod shared;
mod shared_hook;
#[cfg(feature = "pbr-strand")]
pub(crate) mod strand_wgsl;
mod surface_detail_wgsl;
pub(crate) mod translucency_wgsl;
#[cfg_attr(not(feature = "vat"), expect(dead_code, reason = "used by vat"))]
pub(crate) mod wgsl;
#[cfg(feature = "foliage-wind")]
pub(crate) mod wind_wgsl;

pub(crate) use depth_wgsl::{MeshColorMode, OpaqueColorMode};
pub(crate) use lean_wgsl::MeshShadingProfile;
pub use pipeline_key::{GpuBlendMode, MeshPipelineKey};
pub(crate) use shared::{
    ActiveMeshDrawState, LitPipelineLayoutKind, MeshDrawEncoder, SharedLitScene,
    SharedMeshPipelines, SharedMeshResources, lit_layout_kind,
};

/// Second vertex stream of the lit mesh pipelines: one lightmap UV per vertex.
pub(crate) const LIGHTMAP_UV_ATTRS: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![15 => Float32x2];
pub(crate) const INSTANCE_ATTRS: [wgpu::VertexAttribute; 12] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4,
    10 => Float32x4,
    11 => Float32x4,
    12 => Float32x4,
    13 => Float32x4,
    14 => Float32x4
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SceneBindGroupKey {
    pub(crate) shadow_view: wgpu::TextureView,
    pub(crate) shadow_sampler: wgpu::Sampler,
    pub(crate) ibl_sampler: wgpu::Sampler,
    pub(crate) irr_view: wgpu::TextureView,
    pub(crate) pref_view: wgpu::TextureView,
    pub(crate) lut_view: wgpu::TextureView,
    pub(crate) grab_view: wgpu::TextureView,
    pub(crate) clusters_view: wgpu::TextureView,
    pub(crate) volume_view: wgpu::TextureView,
    pub(crate) gobo_view: wgpu::TextureView,
    pub(crate) gobo_sampler: wgpu::Sampler,
}

impl SceneBindGroupKey {
    #[inline]
    pub(crate) fn matches(
        &self,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl_sampler: &wgpu::Sampler,
        irr_view: &wgpu::TextureView,
        pref_view: &wgpu::TextureView,
        lut_view: &wgpu::TextureView,
        grab_view: &wgpu::TextureView,
    ) -> bool {
        self.shadow_view == *shadow_view
            && self.shadow_sampler == *shadow_sampler
            && self.ibl_sampler == *ibl_sampler
            && self.irr_view == *irr_view
            && self.pref_view == *pref_view
            && self.lut_view == *lut_view
            && self.grab_view == *grab_view
    }
}

/// Draws up to `capacity` [`InstanceData`] transforms of a [`MeshData`] with multi-light PBR
/// shading, PCF shadow sampling, 4-slot material textures, and 12 on-demand blend/depth/cull
/// pipeline permutations.
#[derive(Debug)]
pub struct InstancedMeshPass {
    shared: Arc<SharedMeshPipelines>,
    vertex_buf: wgpu::Buffer,
    vertex_capacity: usize,
    index_buf: wgpu::Buffer,
    index_count: u32,
    /// Lightmap UV stream, present once [`Self::ensure_lightmap_uvs`] was called for this pass.
    lightmap_uv_buf: Option<wgpu::Buffer>,
    instance_buf: wgpu::Buffer,
    uniform_buf: OnceLock<wgpu::Buffer>,
    default_scene_bg: OnceLock<wgpu::BindGroup>,
    cached_lit_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    scene_bg_generation: u64,
    buffer_generation: u64,
    instance_content_generation: u64,
    /// Bytes written to the instance buffer by dynamic uploads since this pass was created.
    instance_bytes_written: u64,
    uploaded_words: Vec<u32>,
    use_lit_scene_bg: bool,
    frame: LitFrameBindings,
    capacity: usize,
    count: u32,
    /// Whether the instance buffer is kept across frames (see [`retained`]).
    retained: bool,
}

/// A buffer generation no pass has had before.
fn next_buffer_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl InstancedMeshPass {
    /// Builds an instanced pass over `mesh` for `formats` with room for `capacity` instances.
    pub fn new(
        device: &wgpu::Device,
        formats: TargetFormats,
        mesh: &MeshData,
        capacity: usize,
    ) -> Self {
        Self::with_shared(
            device,
            Arc::new(SharedMeshPipelines::new(device, formats)),
            mesh,
            capacity,
        )
    }

    pub(crate) fn with_shared(
        device: &wgpu::Device,
        shared: Arc<SharedMeshPipelines>,
        mesh: &MeshData,
        capacity: usize,
    ) -> Self {
        let gpu_verts: Vec<GpuVertex> = if mesh.vertices.is_empty() {
            vec![GpuVertex::zeroed()]
        } else {
            mesh.vertices
                .iter()
                .map(GpuVertex::from_mesh_vertex)
                .collect()
        };
        let indices: &[u16] = if mesh.indices.is_empty() {
            &[0, 0, 0]
        } else {
            &mesh.indices
        };

        let vertex_capacity = gpu_verts.len();
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-vb"),
            contents: bytemuck::cast_slice(&gpu_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-mesh-ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-mesh-instances"),
            size: (capacity * std::mem::size_of::<InstanceData>()) as u64,
            usage: instance_buffer_usages(device),
            mapped_at_creation: false,
        });

        Self {
            shared,
            vertex_buf,
            vertex_capacity,
            index_buf,
            index_count: mesh.indices.len() as u32,
            lightmap_uv_buf: None,
            instance_buf,
            uniform_buf: OnceLock::new(),
            default_scene_bg: OnceLock::new(),
            cached_lit_scene_bg: None,
            scene_bg_generation: 0,
            buffer_generation: next_buffer_generation(),
            instance_content_generation: 1,
            instance_bytes_written: 0,
            uploaded_words: Vec::new(),
            use_lit_scene_bg: false,
            frame: LitFrameBindings::default(),
            capacity,
            count: 0,
            retained: false,
        }
    }

    /// Binds the cluster masks and probe light read by the next lit upload.
    pub(crate) fn set_frame_bindings(&mut self, frame: &LitFrameBindings) {
        if self.frame != *frame {
            self.frame = frame.clone();
        }
    }

    /// Binds an optional projected spotlight gobo texture (or multi-gobo atlas) for low-level
    /// [`Self::upload_lit`] / [`Self::upload_lit_ibl`] draws (`None` restores `1 × 1` white).
    pub fn set_spot_gobo_texture(&mut self, texture: Option<&GpuTexture2D>) {
        self.frame.gobo = texture.map(|tex| SpotGoboBinding {
            view: tex.view().clone(),
            nearest: tex.filter() == GpuFilterMode::Nearest,
        });
    }

    fn uniform_buf(&self) -> &wgpu::Buffer {
        self.uniform_buf.get_or_init(|| {
            self.shared
                .resources()
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("relic-mesh-uniforms"),
                    contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
        })
    }

    fn default_scene_bg(&self) -> &wgpu::BindGroup {
        self.default_scene_bg.get_or_init(|| {
            self.shared
                .resources()
                .create_default_scene_bg("relic-mesh-default-scene-bg", self.uniform_buf())
        })
    }

    /// Convenience constructor for instanced unit boxes ([`MeshData::unit_box`]).
    pub fn boxes(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new(device, formats, &MeshData::unit_box(), capacity)
    }

    /// Convenience constructor for instanced unit-radius spheres ([`MeshData::unit_sphere`]).
    pub fn spheres(
        device: &wgpu::Device,
        formats: TargetFormats,
        stacks: u32,
        slices: u32,
        capacity: usize,
    ) -> Self {
        Self::new(
            device,
            formats,
            &MeshData::unit_sphere(stacks, slices),
            capacity,
        )
    }

    /// Convenience constructor for instanced unit horizontal planes ([`MeshData::unit_plane`]).
    pub fn planes(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::new(device, formats, &MeshData::unit_plane(), capacity)
    }

    /// Updates the vertex buffer in place from `mesh` (growing vertex and index buffers if the
    /// vertex or index count changed, e.g. for morph-target deformation).
    pub fn update_vertices(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mesh: &MeshData) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.update_vertices_with(device, &mut uploader, mesh);
    }

    /// Like [`Self::update_vertices`], writing vertex updates through `uploader`.
    pub(crate) fn update_vertices_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        mesh: &MeshData,
    ) {
        let gpu_verts: Vec<GpuVertex> = if mesh.vertices.is_empty() {
            vec![GpuVertex::zeroed()]
        } else {
            mesh.vertices
                .iter()
                .map(GpuVertex::from_mesh_vertex)
                .collect()
        };
        if gpu_verts.len() <= self.vertex_capacity && mesh.indices.len() as u32 == self.index_count
        {
            uploader.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&gpu_verts));
        } else {
            self.vertex_capacity = gpu_verts.len();
            self.vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-mesh-vb"),
                contents: bytemuck::cast_slice(&gpu_verts),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let indices: &[u16] = if mesh.indices.is_empty() {
                &[0, 0, 0]
            } else {
                &mesh.indices
            };
            self.index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-mesh-ib"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.index_count = mesh.indices.len() as u32;
            self.buffer_generation = next_buffer_generation();
        }
        let capacity = self.vertex_capacity;
        if lightmap_uv::sync(
            &mut self.lightmap_uv_buf,
            device,
            uploader.queue(),
            mesh,
            capacity,
        ) {
            self.buffer_generation = next_buffer_generation();
        }
    }

    /// Gives the pass a lightmap UV stream for `mesh` (the mesh this pass draws) if it has none
    /// yet. Call it before drawing with a lightmapped material bind group: until then every
    /// instance reads its lightmap at one point. A mesh without lightmap UVs is read through
    /// its first UV set, and [`Self::update_vertices`] keeps the stream current afterwards.
    pub fn ensure_lightmap_uvs(&mut self, device: &wgpu::Device, mesh: &MeshData) {
        if self.lightmap_uv_buf.is_none() {
            let capacity = self.vertex_capacity;
            self.lightmap_uv_buf = Some(lightmap_uv::create_buffer(device, mesh, capacity));
            self.buffer_generation = next_buffer_generation();
        }
    }

    /// Frees the GPU memory of the pass at once and returns `false`, for the `retain` of a cache
    /// that lets go of it. Dropping the pass is not enough in a browser, where a dropped buffer
    /// keeps its memory until the page collects garbage, which it does without knowing how much
    /// GPU memory waits for it. Only for a pass that no unsubmitted encoder refers to.
    pub(crate) fn destroy_buffers(&self) -> bool {
        self.buffers().for_each(wgpu::Buffer::destroy);
        false
    }

    /// Every GPU buffer the pass owns.
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        [&self.vertex_buf, &self.index_buf, &self.instance_buf]
            .into_iter()
            .chain(self.lightmap_uv_buf.as_ref())
            .chain(self.uniform_buf.get())
    }

    /// Maximum instances per frame before [`Self::ensure_capacity`] reallocates.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Grows the GPU instance buffer (rounding up to the next power of two) when `needed`
    /// exceeds [`Self::capacity`], so dynamic scenes never silently drop instances.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-mesh-instances"),
            size: (new_cap * std::mem::size_of::<InstanceData>()) as u64,
            usage: instance_buffer_usages(device),
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
        self.buffer_generation = next_buffer_generation();
        self.uploaded_words.clear();
        self.instance_content_generation = self.instance_content_generation.wrapping_add(1);
    }

    /// Generation renewed whenever any GPU vertex, index, instance, or lightmap UV buffer owned by
    /// this pass is reallocated. No two passes share one, so a pass that takes the place of another
    /// is told apart from it.
    #[inline]
    pub(crate) fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }

    /// Monotonic generation incremented whenever this pass's per-batch `@group(0)` lit scene bind
    /// group is rebuilt.
    #[inline]
    pub(crate) fn scene_bg_generation(&self) -> u64 {
        self.scene_bg_generation
    }

    /// Monotonic generation incremented whenever the contents of [`Self::instance_buffer`] change.
    #[inline]
    pub(crate) fn instance_content_generation(&self) -> u64 {
        self.instance_content_generation
    }

    /// Bytes written to the instance buffer by dynamic uploads since this pass was created.
    #[inline]
    pub(crate) fn instance_bytes_written(&self) -> u64 {
        self.instance_bytes_written
    }

    pub(super) fn invalidate_uploaded_cache(&mut self) {
        if !self.uploaded_words.is_empty() {
            self.uploaded_words = Vec::new();
        }
        self.instance_content_generation = self.instance_content_generation.wrapping_add(1);
    }

    fn sync_dynamic_instances(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        instances: &[InstanceData],
    ) -> u32 {
        self.ensure_capacity(device, instances.len());
        let n = instances.len().min(self.capacity);
        self.count = n as u32;
        if n == 0 {
            return 0;
        }
        let words: &[u32] = bytemuck::cast_slice(&instances[..n]);
        let prev_len = self.uploaded_words.len();
        if prev_len >= words.len() && self.uploaded_words[..words.len()] == *words {
            return self.count;
        }
        let common = prev_len.min(words.len());
        let first_word = self.uploaded_words[..common]
            .iter()
            .zip(&words[..common])
            .position(|(a, b)| a != b)
            .unwrap_or(common);
        let end_word = if words.len() > prev_len {
            self.uploaded_words.resize(words.len(), 0);
            words.len()
        } else {
            let rel_last = self.uploaded_words[first_word..words.len()]
                .iter()
                .zip(&words[first_word..])
                .rposition(|(a, b)| a != b)
                .unwrap_or(0);
            first_word + rel_last + 1
        };
        self.uploaded_words[first_word..end_word].copy_from_slice(&words[first_word..end_word]);
        uploader.write_buffer(
            &self.instance_buf,
            (first_word * std::mem::size_of::<u32>()) as u64,
            bytemuck::cast_slice(&words[first_word..end_word]),
        );
        self.instance_bytes_written += std::mem::size_of_val(&words[first_word..end_word]) as u64;
        self.instance_content_generation = self.instance_content_generation.wrapping_add(1);
        self.count
    }

    /// Instances uploaded by the last [`Self::upload`] or [`Self::upload_lit`].
    pub fn count(&self) -> u32 {
        self.count
    }

    /// GPU vertex buffer containing this pass's static mesh vertices.
    #[inline]
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buf
    }

    /// GPU `u16` index buffer containing this pass's triangle list.
    #[inline]
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buf
    }

    /// Number of `u16` indices in [`Self::index_buffer`].
    #[inline]
    pub fn index_count(&self) -> u32 {
        self.index_count
    }

    /// GPU instance buffer populated by [`Self::upload`] or [`Self::upload_lit`].
    #[inline]
    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instance_buf
    }

    /// Shared `@group(1)` [`DefaultTextures`] owned by this pass.
    #[inline]
    pub fn default_textures(&self) -> &DefaultTextures {
        &self.shared.resources().defaults
    }

    fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.shared.resources().flush_fallback_init(queue);
    }

    /// Uploads camera, single-sun legacy [`Lighting`], and instances (extra instances beyond
    /// [`Self::capacity`] are dropped). Returns the number of instances that will be drawn.
    pub fn upload(
        &mut self,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &Lighting,
        instances: &[InstanceData],
    ) -> u32 {
        let _ = self.default_scene_bg();
        self.flush_fallback_init(queue);
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(self.uniform_buf(), 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;

        let n = instances.len().min(self.capacity);
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
            self.instance_bytes_written += std::mem::size_of_val(&instances[..n]) as u64;
        }
        self.uploaded_words.clear();
        self.instance_content_generation = self.instance_content_generation.wrapping_add(1);
        self.count = n as u32;
        self.count
    }

    /// Uploads camera, multi-light [`SceneLighting`], bound shadow-atlas view & comparison
    /// sampler, and `instances` (auto-growing the instance buffer if needed).
    ///
    /// Returns the number of uploaded instances.
    pub fn upload_lit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        instances: &[InstanceData],
    ) -> u32 {
        self.upload_lit_ibl(
            device,
            queue,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            None,
            None,
            instances,
        )
    }

    /// Uploads camera, multi-light [`SceneLighting`], shadow-atlas view & sampler, optional
    /// split-sum [`IblEnvironment`], optional 5-mip [`crate::TransmissionGrabChain`] view, and
    /// `instances` (auto-growing the instance buffer if needed).
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level upload binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub fn upload_lit_ibl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        instances: &[InstanceData],
    ) -> u32 {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_lit_ibl_with(
            device,
            &mut uploader,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            instances,
        )
    }

    /// Like [`Self::upload_lit_ibl`], writing uniforms and instances through `uploader`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level upload binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn upload_lit_ibl_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        instances: &[InstanceData],
    ) -> u32 {
        self.upload_lit_ibl_with_right(
            device,
            uploader,
            camera,
            None,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            instances,
        )
    }

    /// Like [`Self::upload_lit_ibl_with`], also uploading an optional stereo `right_camera` for
    /// `VK_KHR_multiview` batches that own a dedicated `@group(0)` uniform buffer (such as beveled
    /// boxes or local reflection-probe batches).
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level upload binds left/right cameras, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn upload_lit_ibl_with_right(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        instances: &[InstanceData],
    ) -> u32 {
        if !self.retained {
            self.ensure_capacity(device, instances.len());
        }
        let uniform_buf = self.uniform_buf.get_or_init(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-mesh-uniforms"),
                contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let (_, rebuilt) = self.shared.resources().update_lit_scene_bg_with_right(
            device,
            uploader,
            uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            right_camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            &self.frame,
        );
        if rebuilt {
            self.scene_bg_generation = self.scene_bg_generation.wrapping_add(1);
        }
        self.use_lit_scene_bg = true;

        if self.retained {
            return self.count;
        }
        self.sync_dynamic_instances(device, uploader, instances)
    }

    /// Uploads only the per-instance stream for a batch drawn against a [`SharedLitScene`]
    /// `@group(0)` bind group (skipping per-batch `9,760` B [`MeshUniforms`] uploads).
    pub(crate) fn upload_instances_only(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        instances: &[InstanceData],
    ) -> u32 {
        if self.retained {
            return self.count;
        }
        self.sync_dynamic_instances(device, uploader, instances)
    }

    /// Records an opaque, untextured instanced draw of all uploaded instances (`0..self.count()`).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_styled(pass, MeshPipelineKey::OPAQUE, None, 0..self.count);
    }

    /// Records an instanced draw for `instance_range` using pipeline permutation `key` and
    /// optional `@group(1)` `material_bg` (`None` binds the `1 × 1` fallback textures).
    pub fn draw_styled(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        self.draw_detailed(pass, key, material_bg, None, instance_range);
    }

    /// [`Self::draw_styled`] that also binds the `@group(2)` surface detail `detail_bg` when
    /// `key` reads it (`None` binds detail with both layers off).
    pub(crate) fn draw_detailed(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        key: MeshPipelineKey,
        material_bg: Option<&wgpu::BindGroup>,
        detail_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        let mut state = ActiveMeshDrawState::default();
        self.draw_detailed_with_state(
            pass,
            key,
            MeshColorMode::STANDARD,
            None,
            material_bg,
            detail_bg,
            instance_range,
            &mut state,
        );
    }

    pub(crate) fn draw_detailed_with_state<'a, E: MeshDrawEncoder<'a>>(
        &'a self,
        pass: &mut E,
        key: MeshPipelineKey,
        mode: MeshColorMode,
        scene_bg_override: Option<&'a wgpu::BindGroup>,
        material_bg: Option<&'a wgpu::BindGroup>,
        detail_bg: Option<&'a wgpu::BindGroup>,
        instance_range: Range<u32>,
        state: &mut ActiveMeshDrawState,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let scene_bg = scene_bg_override.unwrap_or_else(|| {
            if self.use_lit_scene_bg {
                self.cached_lit_scene_bg
                    .as_ref()
                    .map_or_else(|| self.default_scene_bg(), |(_, bg)| bg)
            } else {
                self.default_scene_bg()
            }
        });
        let resources = self.shared.resources();
        let next_layout = lit_layout_kind(key, mode.profile);

        if state.pipeline != Some((key, mode)) {
            let prev_layout = state
                .pipeline
                .map(|(prev_k, prev_m)| lit_layout_kind(prev_k, prev_m.profile));
            if prev_layout != Some(next_layout) {
                state.bg0_ptr = 0;
                state.bg1_ptr = 0;
                state.bg2_ptr = 0;
                if prev_layout == Some(LitPipelineLayoutKind::LeanUntextured) {
                    state.batch_ptr = 0;
                }
            }
            pass.set_mesh_pipeline(self.shared.pipeline_for_mode(key, mode));
            state.pipeline = Some((key, mode));
        }
        let bg0_ptr = std::ptr::from_ref(scene_bg) as usize;
        if state.bg0_ptr != bg0_ptr {
            pass.set_mesh_bind_group(0, scene_bg);
            state.bg0_ptr = bg0_ptr;
        }
        if next_layout != LitPipelineLayoutKind::LeanUntextured {
            let mat_bg = material_bg.unwrap_or_else(|| resources.defaults.bind_group());
            let bg1_ptr = std::ptr::from_ref(mat_bg) as usize;
            if state.bg1_ptr != bg1_ptr {
                pass.set_mesh_bind_group(1, mat_bg);
                state.bg1_ptr = bg1_ptr;
            }
            if next_layout == LitPipelineLayoutKind::Detail {
                let det_bg = detail_bg.unwrap_or_else(|| resources.no_detail_bind_group());
                let bg2_ptr = std::ptr::from_ref(det_bg) as usize;
                if state.bg2_ptr != bg2_ptr {
                    pass.set_mesh_bind_group(2, det_bg);
                    state.bg2_ptr = bg2_ptr;
                }
            }
        }
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if state.batch_ptr != batch_ptr {
            pass.set_mesh_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_mesh_vertex_buffer(1, self.instance_buf.slice(..));
            if next_layout != LitPipelineLayoutKind::LeanUntextured {
                let lightmap_uvs = self
                    .lightmap_uv_buf
                    .as_ref()
                    .unwrap_or_else(|| resources.no_lightmap_uvs());
                pass.set_mesh_vertex_buffer(2, lightmap_uvs.slice(..));
            }
            pass.set_mesh_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            state.batch_ptr = batch_ptr;
        }
        pass.draw_mesh_indexed(0..self.index_count, 0, start..end);
    }

    /// Records `instance_range` of this mesh batch into an active [`crate::ShadowPass`] render
    /// pass (call [`crate::ShadowPass::bind_pipeline`] and
    /// [`crate::ShadowAtlas::set_tile_viewport`] first) using zero extra vertex buffers.
    pub fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot_bind_group: &wgpu::BindGroup,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        pass.set_bind_group(0, slot_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Records alpha-masked (`alpha_cutoff > 0.0`) instances into an active [`crate::ShadowPass`]
    /// render pass (call [`crate::ShadowPass::bind_cutout_pipeline`] and
    /// [`crate::ShadowAtlas::set_tile_viewport`] first).
    pub fn draw_shadow_cutout(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot_bind_group: &wgpu::BindGroup,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let mat_bg = material_bg.unwrap_or_else(|| self.shared.resources().defaults.bind_group());
        pass.set_bind_group(0, slot_bind_group, &[]);
        pass.set_bind_group(1, mat_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Tracked shadow draw inside a slot where `@group(0)` is already bound for the active shadow
    /// pipeline, skipping redundant vertex/index buffer binds across consecutive BVH ranges.
    pub(crate) fn draw_shadow_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instance_range: Range<u32>,
        active_batch_ptr: &mut usize,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if *active_batch_ptr != batch_ptr {
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            *active_batch_ptr = batch_ptr;
        }
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Tracked alpha-cutout shadow draw inside a slot where `@group(0)` is already bound,
    /// deduplicating `@group(1)` and vertex/index buffer binds across consecutive ranges.
    pub(crate) fn draw_shadow_cutout_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        material_bg: Option<&wgpu::BindGroup>,
        instance_range: Range<u32>,
        active_batch_ptr: &mut usize,
        active_mat_ptr: &mut usize,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let mat_bg = material_bg.unwrap_or_else(|| self.shared.resources().defaults.bind_group());
        let mat_ptr = std::ptr::from_ref(mat_bg) as usize;
        if *active_mat_ptr != mat_ptr {
            pass.set_bind_group(1, mat_bg, &[]);
            *active_mat_ptr = mat_ptr;
        }
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if *active_batch_ptr != batch_ptr {
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            *active_batch_ptr = batch_ptr;
        }
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_light_and_uniform_layouts_are_16_byte_aligned_and_materials_compose() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 192);
        assert_eq!(std::mem::size_of::<InstanceData>() % 16, 0);
        assert!(std::mem::size_of::<InstanceData>() <= 16_384);
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<GpuLight>() % 16, 0);
        assert!(std::mem::size_of::<GpuLight>() <= 16_384);
        assert_eq!(MAX_LIGHTS, 128);
        assert_eq!(MAX_SHADOW_MAPS, 16);
        #[cfg(not(feature = "foliage-wind"))]
        assert_eq!(std::mem::size_of::<MeshUniforms>(), 11_056);
        #[cfg(feature = "foliage-wind")]
        assert_eq!(std::mem::size_of::<MeshUniforms>(), 11_088);
        assert_eq!(std::mem::size_of::<MeshUniforms>() % 16, 0);
        assert!(std::mem::size_of::<MeshUniforms>() <= 16_384);

        for i in 0..MeshPipelineKey::KEY_COUNT {
            assert_eq!(MeshPipelineKey::from_index(i).index(), i);
        }

        let gold = Material::metal([0.9, 0.7, 0.2], 0.08).with_rim(0.4);
        let inst = InstanceData::sphere(Vec3::ONE, 0.75, [0.0; 3])
            .with_material(gold)
            .with_glow(0.3)
            .with_opacity(0.65)
            .with_normal_scale(1.25)
            .with_uv_transform([2.0, 3.0], [0.25, 0.5])
            .with_receive_shadow(false)
            .with_clearcoat(0.85, 0.06)
            .with_transmission(0.92, 1.52, 0.7)
            .with_sheen(0.8, 0.35, [0.5, 0.2, 1.0])
            .with_ao_intensity(0.6)
            .with_alpha_cutoff(0.45)
            .unfogged();
        assert!((inst.color_metallic[3] - 1.0).abs() < 1e-6);
        assert!((inst.material_params[0] - 0.08).abs() < 1e-6);
        assert!((inst.material_params[2] - 0.65).abs() < 1e-6);
        assert!((inst.material_params[3] - 1.25).abs() < 1e-6);
        assert_eq!(inst.uv_transform, [2.0, 3.0, 0.25, 0.5]);
        assert!(inst.shadow_flags[0].abs() < 1e-6);
        assert!((inst.shadow_flags[1] - 0.6).abs() < 1e-6);
        assert!((inst.shadow_flags[2] - 0.45).abs() < 1e-6);
        assert!((inst.shadow_flags[3] - 0.7).abs() < 1e-6);
        assert!((inst.physical_params[0] - 0.85).abs() < 1e-6);
        assert!((inst.physical_params[1] - 0.06).abs() < 1e-6);
        assert!((inst.physical_params[2] - 0.92).abs() < 1e-6);
        assert!((inst.physical_params[3] - 1.52).abs() < 1e-6);
        assert!((inst.sheen_params[0] - 0.4).abs() < 1e-6);
        assert!((inst.sheen_params[3] - 0.35).abs() < 1e-6);
        assert!((inst.pos_emissive[3] - 0.3).abs() < 1e-6);
        assert!(inst.scale_fog[3].abs() < 1e-6);

        let e = inst.emissive().with_glow(2.0);
        assert!(
            e.pos_emissive[3] < 0.0,
            "glow must not cancel flat emissive"
        );
        assert_eq!(e.position(), Vec3::ONE);
    }

    #[test]
    fn gpu_light_constructors_encode_kinds_and_spot_cones_correctly() {
        let dir = GpuLight::directional(Vec3::new(0.0, 2.0, 0.0), [1.0, 0.9, 0.8], 1.5)
            .with_shadow_slot(2)
            .with_shadow_normal_offset(0.02);
        assert!(dir.pos_kind[3].abs() < 1e-6);
        assert!((dir.dir_range[1] - 1.0).abs() < 1e-6);
        assert!((dir.spot_shadow[2] - 2.0).abs() < 1e-6);
        assert!((dir.spot_shadow[3] - 0.02).abs() < 1e-6);

        let pt = GpuLight::point(Vec3::new(1.0, 2.0, 3.0), [0.2, 0.8, 1.0], 4.0, 12.0);
        assert!((pt.pos_kind[3] - 1.0).abs() < 1e-6);
        assert!((pt.dir_range[3] - 12.0).abs() < 1e-6);

        let spot = GpuLight::spot(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::NEG_Y,
            [1.0, 1.0, 1.0],
            3.0,
            20.0,
            0.3,
            0.6,
        )
        .with_shadow_slot(0);
        assert!((spot.pos_kind[3] - 2.0).abs() < 1e-6);
        // `dir_range.xyz` points *towards* the light (`-shine_direction == +Y`).
        assert!((spot.dir_range[1] - 1.0).abs() < 1e-6);
        assert!(spot.spot_shadow[0] > spot.spot_shadow[1]);
        assert!(spot.spot_shadow[2].abs() < 1e-6);

        let hemi = GpuLight::hemisphere(Vec3::Y, [0.6, 0.7, 1.0], [0.2, 0.15, 0.1], 0.5)
            .with_shadow_slot(1);
        assert!((hemi.pos_kind[3] - 3.0).abs() < 1e-6);
        // Hemisphere ground RGB in `spot_shadow.xyz` must not be clobbered by `with_shadow_slot`.
        assert!((hemi.spot_shadow[2] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn directional_and_spot_pcf_shadows_darken_occluded_ground_pixels() {
        use relic_core::OrthographicCamera;

        use crate::{
            DEFAULT_SHADOW_BIAS, GpuContext, OffscreenTarget, ShadowAtlas, ShadowPass,
            directional_shadow_matrix, spot_shadow_matrix,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 1024);
        let shadow_pass = ShadowPass::new(&gpu.device);

        // Top-down orthographic camera spanning [-3..+3] on X and Z.
        // World (0, 0, -1.5) maps to y = 24 (upper half), world (0, 0, +1.5) maps to y = 72 (lower half).
        let cam = OrthographicCamera::new(3.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        let mut ground = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let mut occluders = InstancedMeshPass::boxes(&gpu.device, formats, 4);

        // 1) Single directional shadow caster (45° from +X/+Y): occluder box at (1.5, 1.5, -1.5)
        //    casts a shadow directly onto world (0.0, 0.0, -1.5) while leaving (0.0, 0.0, +1.5) unshadowed!
        let dir_light_vec = Vec3::new(1.0, 1.0, 0.0);
        let dir_vp = directional_shadow_matrix(dir_light_vec, Vec3::ZERO, 5.0);
        shadow_pass.upload_slot(&gpu.queue, 0, dir_vp);

        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, dir_vp, DEFAULT_SHADOW_BIAS);

        let lighting = SceneLighting {
            ambient_intensity: 0.08,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::directional(dir_light_vec, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0),
            ],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        let ground_inst = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(10.0, 1.0, 10.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.6)
        .unfogged()];
        let occluder_inst = [InstanceData::box_at(
            Vec3::new(1.5, 1.5, -1.5),
            Vec3::splat(1.2),
            Quat::IDENTITY,
            [0.4, 0.4, 0.4],
        )
        .unfogged()];

        ground.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &ground_inst,
        );
        occluders.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &occluder_inst,
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut spass = atlas.begin_pass(&mut enc);
            shadow_pass.bind_pipeline(&mut spass);
            atlas.set_tile_viewport(&mut spass, 0, 1);
            ground.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
            occluders.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
        }
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            ground.draw(&mut cpass);
            occluders.draw(&mut cpass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let px = |buf: &[u8], x: u32, y: u32| -> u8 { buf[((y * w + x) * 4) as usize] };
        let shadowed_dir = px(&rgba, 48, 24);
        let unshadowed_dir = px(&rgba, 48, 72);
        assert!(
            unshadowed_dir > shadowed_dir + 80,
            "directional PCF shadow must darken occluded ground (shadowed={shadowed_dir}, lit={unshadowed_dir})"
        );

        // 2) Two-caster 2×2 tiled atlas with a shadow-casting SpotLight in slot 1!
        let spot_pos = Vec3::new(1.5, 3.0, 1.5);
        let spot_target = Vec3::new(0.0, 0.0, 1.5);
        let spot_shine = spot_target - spot_pos;
        let spot_vp = spot_shadow_matrix(spot_pos, spot_shine, 0.55, 0.5, 15.0);
        shadow_pass.upload_slot(&gpu.queue, 0, dir_vp);
        shadow_pass.upload_slot(&gpu.queue, 1, spot_vp);

        let mut two_shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        two_shadows[0] = atlas.slot_descriptor(0, 2, dir_vp, DEFAULT_SHADOW_BIAS);
        two_shadows[1] = atlas.slot_descriptor(1, 2, spot_vp, DEFAULT_SHADOW_BIAS);

        let spot_only_lighting = SceneLighting {
            ambient_intensity: 0.05,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::directional(dir_light_vec, [1.0, 1.0, 1.0], 0.0).with_shadow_slot(0),
                GpuLight::spot(
                    spot_pos,
                    spot_shine,
                    [1.0, 1.0, 1.0],
                    18.0,
                    20.0,
                    0.35,
                    0.55,
                )
                .with_shadow_slot(1),
            ],
            shadows: two_shadows,
            shadow_count: 2,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        // Place occluder directly halfway between spot_pos (1.5, 3.0, 1.5) and spot_target (0, 0, 1.5)
        // at (0.75, 1.5, 1.5) in frame A, vs no occluder in frame B!
        let spot_occluder =
            [InstanceData::sphere(Vec3::new(0.75, 1.5, 1.5), 0.45, [0.3, 0.3, 0.3]).unfogged()];
        let mut sphere_occluder = InstancedMeshPass::spheres(&gpu.device, formats, 16, 24, 2);

        let render_spot = |with_blocker: bool,
                           ground_pass: &mut InstancedMeshPass,
                           blocker_pass: &mut InstancedMeshPass|
         -> u8 {
            ground_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &spot_only_lighting,
                atlas.view(),
                atlas.sampler(),
                &ground_inst,
            );
            let slice: &[InstanceData] = if with_blocker { &spot_occluder } else { &[] };
            blocker_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &spot_only_lighting,
                atlas.view(),
                atlas.sampler(),
                slice,
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut spass = atlas.begin_pass(&mut enc);
                shadow_pass.bind_pipeline(&mut spass);
                for slot in 0..2 {
                    atlas.set_tile_viewport(&mut spass, slot, 2);
                    ground_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(slot), 0..1);
                    if with_blocker {
                        blocker_pass.draw_shadow(
                            &mut spass,
                            shadow_pass.slot_bind_group(slot),
                            0..1,
                        );
                    }
                }
            }
            {
                let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                ground_pass.draw(&mut cpass);
            }
            gpu.queue.submit([enc.finish()]);
            let out = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            px(&out, 48, 72)
        };

        let spot_unblocked = render_spot(false, &mut ground, &mut sphere_occluder);
        let spot_blocked = render_spot(true, &mut ground, &mut sphere_occluder);
        assert!(
            spot_unblocked > spot_blocked + 70,
            "2x2 tiled spot shadow must darken occluded ground (blocked={spot_blocked}, unblocked={spot_unblocked})"
        );
    }

    #[test]
    fn alpha_and_additive_blending_and_double_sided_culling_work() {
        use std::f32::consts::FRAC_PI_2;

        use relic_core::OrthographicCamera;

        use crate::{GpuContext, OffscreenTarget};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (48_u32, 48_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let cam = OrthographicCamera::new(1.0, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);

        // Unit plane lies on XZ with +Y normal; rotating +90° around X makes normal +Z (facing camera at +Z).
        let face_cam = Quat::from_rotation_x(FRAC_PI_2);
        let face_away = Quat::from_rotation_x(-FRAC_PI_2);

        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 4);
        let lighting = Lighting::default();

        let bg_red = InstanceData::new(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::splat(3.0),
            face_cam,
            [0.6, 0.0, 0.0],
        )
        .emissive()
        .unfogged();
        let fg_green = InstanceData::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::splat(3.0),
            face_cam,
            [0.0, 0.8, 0.0],
        )
        .emissive()
        .with_opacity(0.5)
        .unfogged();
        let back_blue = InstanceData::new(
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::splat(3.0),
            face_away,
            [0.0, 0.0, 1.0],
        )
        .emissive()
        .unfogged();

        planes.upload(&gpu.queue, &cam, &lighting, &[bg_red, fg_green, back_blue]);

        let center_px = |rgba: &[u8]| -> [u8; 4] {
            let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };

        // 1) Opaque red background alone.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        let red_only = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(red_only[0] > 180 && red_only[1] < 10);

        // 2) Alpha-blended 50% green over opaque red attenuates red and adds green.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
            planes.draw_styled(&mut pass, MeshPipelineKey::ALPHA, None, 1..2);
        }
        gpu.queue.submit([enc.finish()]);
        let alpha_mix = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(
            alpha_mix[0] < red_only[0] - 25 && alpha_mix[0] > 100 && alpha_mix[1] > 140,
            "alpha blend must attenuate background red while mixing green (red_only={red_only:?}, alpha_mix={alpha_mix:?})"
        );

        // 3) Additive 50% green over opaque red preserves full red while adding green.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
            planes.draw_styled(&mut pass, MeshPipelineKey::ADDITIVE, None, 1..2);
        }
        gpu.queue.submit([enc.finish()]);
        let additive_mix = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(
            additive_mix[0] >= red_only[0].saturating_sub(2) && additive_mix[1] > 140,
            "additive blend must preserve red while adding green (red_only={red_only:?}, additive={additive_mix:?})"
        );

        // 4) Back-facing plane is culled when double_sided=false and rendered when double_sided=true.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 2..3);
        }
        gpu.queue.submit([enc.finish()]);
        let culled = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert_eq!(culled[2], 0, "backface must be culled by default");

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(
                &mut pass,
                MeshPipelineKey::new(GpuBlendMode::Opaque, true, true),
                None,
                2..3,
            );
        }
        gpu.queue.submit([enc.finish()]);
        let two_sided = center_px(&target.read_rgba(&gpu.device, &gpu.queue).expect("readback"));
        assert!(
            two_sided[2] > 220,
            "double_sided=true must render back-facing geometry, got {two_sided:?}"
        );
    }

    #[test]
    fn point_and_hemisphere_lights_and_uv_transform_and_receive_shadow_toggle_work() {
        use relic_core::OrthographicCamera;

        use crate::{
            DEFAULT_SHADOW_BIAS, GpuContext, GpuFilterMode, GpuTexture2D, GpuTextureDesc,
            GpuWrapMode, MaterialBindGroup, OffscreenTarget, ShadowAtlas, ShadowPass,
            directional_shadow_matrix,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 512);
        let shadow_pass = ShadowPass::new(&gpu.device);
        let cam = OrthographicCamera::new(3.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        // 1) Point light with finite range = 1.6 at (-1.5, 0.9, 0.0) illuminates left side of ground
        //    while right side (+1.8, 0.0, 0.0, dist > 3.3 > range) receives only hemisphere sky fill.
        let lighting = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            // The checks compare light colours: read radiance, not the display transform.
            hdr_output: true,
            lights: vec![
                GpuLight::point(Vec3::new(-1.5, 0.9, 0.0), [1.0, 0.15, 0.05], 3.5, 1.8),
                GpuLight::hemisphere(Vec3::Y, [0.05, 0.25, 0.9], [0.4, 0.1, 0.0], 0.35),
            ],
            ..SceneLighting::default()
        };
        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let floor = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(8.0, 1.0, 8.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.7)
        .unfogged()];
        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &floor,
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * w + x) * 4) as usize;
            [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
        };
        let under_point = px(&rgba, 16, 32);
        let outside_range = px(&rgba, 56, 32);
        assert!(
            under_point[0] > outside_range[0] + 100,
            "point light must illuminate inside range and cut off outside ({under_point:?} vs {outside_range:?})"
        );
        assert!(
            outside_range[2] > outside_range[0] + 50,
            "hemisphere sky (+Y) must tint upward-facing floor blue outside point range, got {outside_range:?}"
        );

        // 2) `with_receive_shadow(false)` ignores cast shadow while `with_uv_transform` shifts UVs.
        let dir_vp = directional_shadow_matrix(Vec3::Y, Vec3::ZERO, 4.0);
        shadow_pass.upload_slot(&gpu.queue, 0, dir_vp);
        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, dir_vp, DEFAULT_SHADOW_BIAS);
        let shadow_lighting = SceneLighting {
            ambient_intensity: 0.05,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            hdr_output: true,
            lights: vec![GpuLight::directional(Vec3::Y, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0)],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };
        // Occluder directly above origin (0, 2, 0), outside camera view? Wait: top-down camera sees (0,2,0),
        // so use angled light (1, 1, 0) with occluder at (2, 2, 0) casting onto (0, 0, 0)!
        let angled = Vec3::new(1.0, 1.0, 0.0);
        let angled_vp = directional_shadow_matrix(angled, Vec3::ZERO, 5.0);
        shadow_pass.upload_slot(&gpu.queue, 0, angled_vp);
        let mut angled_shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        angled_shadows[0] = atlas.slot_descriptor(0, 1, angled_vp, DEFAULT_SHADOW_BIAS);
        let angled_lighting = SceneLighting {
            lights: vec![GpuLight::directional(angled, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0)],
            shadows: angled_shadows,
            ..shadow_lighting
        };
        let mut boxes = InstancedMeshPass::boxes(&gpu.device, formats, 2);
        let blocker = [InstanceData::box_at(
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::splat(1.4),
            Quat::IDENTITY,
            [0.5, 0.5, 0.5],
        )
        .unfogged()];

        // 2×1 red/green texture shifted by uv_offset = [0.5, 0.0] with uv_scale = [0.0, 0.0] samples u=0.75 (green)!
        let checker = GpuTexture2D::new(
            &gpu.device,
            &gpu.queue,
            GpuTextureDesc::srgb(2, 1)
                .with_filter(GpuFilterMode::Nearest)
                .with_wrap(GpuWrapMode::Repeat),
            &[255, 0, 0, 255, 0, 255, 0, 255],
        );
        let mat_bg = MaterialBindGroup::from_textures(
            planes.default_textures(),
            &gpu.device,
            Some(&checker),
            None,
            None,
            None,
        );

        let render_center = |recv_shadow: bool,
                             planes_pass: &mut InstancedMeshPass,
                             boxes_pass: &mut InstancedMeshPass|
         -> [u8; 4] {
            let inst = [floor[0]
                .with_receive_shadow(recv_shadow)
                .with_uv_transform([0.0, 0.0], [0.75, 0.5])];
            planes_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &angled_lighting,
                atlas.view(),
                atlas.sampler(),
                &inst,
            );
            boxes_pass.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                &angled_lighting,
                atlas.view(),
                atlas.sampler(),
                &blocker,
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut spass = atlas.begin_pass(&mut enc);
                shadow_pass.bind_pipeline(&mut spass);
                atlas.set_tile_viewport(&mut spass, 0, 1);
                planes_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
                boxes_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
            }
            {
                let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                planes_pass.draw_styled(&mut cpass, MeshPipelineKey::OPAQUE, Some(&mat_bg), 0..1);
            }
            gpu.queue.submit([enc.finish()]);
            let out = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            px(&out, 32, 32)
        };

        let shadowed_center = render_center(true, &mut planes, &mut boxes);
        let unshadowed_center = render_center(false, &mut planes, &mut boxes);
        assert!(
            unshadowed_center[1] > 180
                && unshadowed_center[1] > unshadowed_center[0].saturating_mul(3)
                && unshadowed_center[1] > shadowed_center[1] + 80,
            "receive_shadow(false) + uv_transform must stay brightly lit in green texel ({unshadowed_center:?} vs shadowed {shadowed_center:?})"
        );
    }

    #[test]
    fn many_simultaneous_point_lights_exceeding_32_illuminate_grid_and_hdr_output_preserves_radiance()
     {
        use relic_core::OrthographicCamera;

        use crate::{GpuContext, OffscreenTarget, ShadowAtlas};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        let cam = OrthographicCamera::new(4.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 8.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        // Place 64 distinct short-range point lights across an 8×8 grid (`[-3.5..=3.5]^2`).
        // The last lights (indices 32..64, bottom half of the grid `z > 0`) MUST execute in the
        // 128-light uniform array — if truncated at 16 or 32, the bottom half would stay black!
        let mut lights = Vec::with_capacity(64);
        for row in 0..8 {
            for col in 0..8 {
                let x = -3.5 + col as f32;
                let z = -3.5 + row as f32;
                let color = if row >= 4 {
                    [0.1, 0.85, 1.0]
                } else {
                    [1.0, 0.45, 0.1]
                };
                lights.push(GpuLight::point(Vec3::new(x, 0.55, z), color, 1.4, 1.25));
            }
        }
        assert_eq!(lights.len(), 64);

        let lighting = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            // The checks compare light colours: read radiance, not the display transform.
            hdr_output: true,
            lights,
            ..SceneLighting::default()
        };

        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let floor = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(8.0, 1.0, 8.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.75)
        .unfogged()];

        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.dummy_view(),
            atlas.sampler(),
            &floor,
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };

        // Light #0 at (-3.5, -3.5) -> warm orange in top-left quadrant;
        // Light #63 at (+3.5, +3.5) -> cool cyan in bottom-right quadrant (requires index 63 > 32!).
        let top_left = px(6, 6);
        let bottom_right = px(90, 90);
        assert!(
            top_left[0] > 120 && top_left[0] > top_left[2] + 60,
            "light #0 must illuminate top-left warm orange, got {top_left:?}"
        );
        assert!(
            bottom_right[2] > 120 && bottom_right[2] > bottom_right[0] + 60,
            "light #63 (> 32 lights) must illuminate bottom-right cyan, got {bottom_right:?}"
        );
    }

    #[test]
    fn ibl_chrome_sphere_reflects_hdr_environment_with_skybox_pass() {
        use relic_core::PerspectiveCamera;

        use crate::{GpuContext, IblCache, OffscreenTarget, ShadowAtlas, SkyboxParams, SkyboxPass};

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);

        // Bright golden top hemisphere (`[4.5, 2.5, 0.4]`) over deep dark blue ground (`[0.01, 0.01, 0.03]`).
        let (eq_w, eq_h) = (64_u32, 32_u32);
        let mut eq_pixels = Vec::with_capacity((eq_w * eq_h) as usize);
        for y in 0..eq_h {
            let c = if y < eq_h / 2 {
                [4.5, 2.5, 0.4]
            } else {
                [0.01, 0.01, 0.03]
            };
            for _ in 0..eq_w {
                eq_pixels.push(c);
            }
        }
        let mut ibl_cache = IblCache::new(&gpu.device);
        let ibl_env =
            ibl_cache.bake_equirectangular(&gpu.device, &gpu.queue, eq_w, eq_h, &eq_pixels);

        let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 60.0)
            .look_at(Vec3::new(0.0, 0.0, 3.2), Vec3::ZERO);

        // Zero direct lights, zero ambient — 100% of illumination comes from Split-Sum IBL!
        let ibl_only = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 1.0,
            rim_intensity: 0.0,
            lights: Vec::new(),
            ibl_intensity: 1.0,
            hdr_output: true,
            ..SceneLighting::default()
        };
        let mut spheres = InstancedMeshPass::spheres(&gpu.device, formats, 32, 48, 2);
        let chrome = [InstanceData::sphere(Vec3::ZERO, 0.9, [1.0, 1.0, 1.0])
            .with_metallic(1.0)
            .with_roughness(0.05)
            .unfogged()];
        spheres.upload_lit_ibl(
            &gpu.device,
            &gpu.queue,
            &cam,
            &ibl_only,
            atlas.dummy_view(),
            atlas.sampler(),
            Some(&ibl_env),
            None,
            &chrome,
        );

        let mut skybox = SkyboxPass::new(&gpu.device, formats);
        skybox.prepare(
            &gpu.device,
            &gpu.queue,
            &cam,
            &ibl_env,
            SkyboxParams::new().with_background_blur(0.0),
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            spheres.draw(&mut pass);
            skybox.draw(&mut pass);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px = |x: u32, y: u32| -> [u8; 3] {
            let i = ((y * w + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };

        // Upper half of the mirror-chrome sphere (48, 34) reflects +Y golden sky;
        // lower half of the mirror-chrome sphere (48, 62) reflects -Y dark ground!
        let sphere_upper = px(48, 34);
        let sphere_lower = px(48, 62);
        let sky_corner = px(8, 8);
        assert!(
            sphere_upper[0] > 180 && sphere_upper[0] > sphere_upper[2] + 60,
            "mirror-chrome sphere upper hemisphere must reflect golden HDR IBL sky, got {sphere_upper:?}"
        );
        assert!(
            sphere_lower[0] + 100 < sphere_upper[0],
            "mirror-chrome sphere lower hemisphere must reflect dark IBL ground ({sphere_lower:?} vs {sphere_upper:?})"
        );
        assert!(
            sky_corner[0] > 200,
            "skybox pass must render HDR sky at far depth behind sphere, got {sky_corner:?}"
        );
    }

    #[test]
    fn physical_material_transmission_refracts_stripe_and_alpha_cutoff_discards_texels() {
        use std::f32::consts::FRAC_PI_2;

        use relic_core::{OrthographicCamera, PerspectiveCamera};

        use crate::{
            GpuContext, GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode,
            MaterialBindGroup, OffscreenTarget, ShadowAtlas, TransmissionGrabChain,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (96_u32, 96_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let mut atlas = ShadowAtlas::with_size(&gpu.device, 64);
        atlas.ensure_initialized(&gpu.queue);
        let mut grab = TransmissionGrabChain::new(&gpu.device, w, h);

        let cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);

        // Narrow bright red vertical stripe at x = 0, z = -1.5 (width 0.34) behind a glass sphere
        // of radius 1.0 at the origin. At ior = 1.0, off-center pixel x = 35 (`world x ≈ -0.45`)
        // looks straight past the narrow stripe into pure black background; at ior = 1.55 with
        // thickness = 1.2, convex-lens refraction bends the ray inward onto the bright red stripe!
        let mut stripe_pass = InstancedMeshPass::boxes(&gpu.device, formats, 2);
        let stripe = [InstanceData::box_at(
            Vec3::new(0.0, 0.0, -1.5),
            Vec3::new(0.34, 3.0, 0.1),
            Quat::IDENTITY,
            [1.0, 0.02, 0.02],
        )
        .emissive()
        .unfogged()];

        let dark_scene = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: Vec::new(),
            ..SceneLighting::default()
        };
        stripe_pass.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &dark_scene,
            atlas.dummy_view(),
            atlas.sampler(),
            &stripe,
        );

        let mut sphere_pass = InstancedMeshPass::spheres(&gpu.device, formats, 32, 48, 2);
        let render_glass = |ior: f32,
                            sp: &mut InstancedMeshPass,
                            grab_chain: &mut TransmissionGrabChain|
         -> Vec<u8> {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
                stripe_pass.draw(&mut pass);
            }
            grab_chain.capture_target(&gpu.device, &gpu.queue, &mut enc, &target);

            let glass = [InstanceData::sphere(Vec3::ZERO, 1.0, [1.0, 1.0, 1.0])
                .with_metallic(0.0)
                .with_roughness(0.05)
                .with_transmission(0.95, ior, 1.25)
                .unfogged()];
            sp.upload_lit_ibl(
                &gpu.device,
                &gpu.queue,
                &cam,
                &dark_scene,
                atlas.dummy_view(),
                atlas.sampler(),
                None,
                Some(grab_chain.view()),
                &glass,
            );
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("refractive-sphere-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target.resolve_view(),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: target.depth_view().unwrap_or_else(|| unreachable!()),
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                sp.draw(&mut pass);
            }
            gpu.queue.submit([enc.finish()]);
            target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
        };

        let no_refract = render_glass(1.0, &mut sphere_pass, &mut grab);
        let refracted = render_glass(1.55, &mut sphere_pass, &mut grab);

        // Count red-lit pixels across the sphere's horizontal centerline (`y = 48`, `x in 24..72`):
        // convex glass refraction (`ior = 1.55`) magnifies the narrow red stripe across noticeably
        // more pixels than `ior = 1.0`!
        let red_span = |rgba: &[u8]| -> usize {
            (24..72_u32)
                .filter(|&x| rgba[((48 * w + x) * 4) as usize] > 90)
                .count()
        };
        let span_ior_1 = red_span(&no_refract);
        let span_ior_glass = red_span(&refracted);
        assert!(
            span_ior_glass >= span_ior_1 + 6,
            "ior=1.55 glass sphere must refract/magnify red background stripe wider than ior=1.0 (1.0={span_ior_1} px, 1.55={span_ior_glass} px)"
        );

        // 2) Alpha-cutout checkerboard quad (`alpha_cutoff = 0.5`) in front of a bright blue backdrop.
        let ortho_cam = OrthographicCamera::new(1.5, 1.0, 0.1, 20.0)
            .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let face_cam = Quat::from_rotation_x(FRAC_PI_2);
        let checker_rgba: [u8; 16] = [
            255, 220, 0, 255, // top-left: opaque yellow (`a = 1.0 >= 0.5`)
            255, 220, 0, 0, // top-right: transparent (`a = 0.0 < 0.5` -> discarded!)
            255, 220, 0, 0, // bottom-left: transparent -> discarded!
            255, 220, 0, 255, // bottom-right: opaque yellow
        ];
        let cutout_tex = GpuTexture2D::new(
            &gpu.device,
            &gpu.queue,
            GpuTextureDesc::srgb(2, 2)
                .with_filter(GpuFilterMode::Nearest)
                .with_wrap(GpuWrapMode::ClampToEdge),
            &checker_rgba,
        );
        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 4);
        let cutout_bg = MaterialBindGroup::from_textures(
            planes.default_textures(),
            &gpu.device,
            Some(&cutout_tex),
            None,
            None,
            None,
        );
        let quads = [
            InstanceData::new(
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::splat(4.0),
                face_cam,
                [0.0, 0.25, 1.0],
            )
            .emissive()
            .unfogged(),
            InstanceData::new(
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::splat(2.4),
                face_cam,
                [1.0, 1.0, 1.0],
            )
            .emissive()
            .with_alpha_cutoff(0.5)
            .unfogged(),
        ];
        planes.upload(&gpu.queue, &ortho_cam, &Lighting::default(), &quads);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, None, 0..1);
            planes.draw_styled(&mut pass, MeshPipelineKey::OPAQUE, Some(&cutout_bg), 1..2);
        }
        gpu.queue.submit([enc.finish()]);
        let cutout_out = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let px_at = |x: u32, y: u32| -> [u8; 3] {
            let i = ((y * w + x) * 4) as usize;
            [cutout_out[i], cutout_out[i + 1], cutout_out[i + 2]]
        };
        // Check opposite quadrants of the masked foreground quad: one keeps yellow, the discarded
        // cell reveals the bright blue backdrop behind it!
        let q_left = px_at(28, 28);
        let q_right = px_at(68, 28);
        let has_yellow =
            (q_left[0] > 200 && q_left[2] < 30) || (q_right[0] > 200 && q_right[2] < 30);
        let has_blue_bg =
            (q_left[2] > 200 && q_left[0] < 30) || (q_right[2] > 200 && q_right[0] < 30);
        assert!(
            has_yellow && has_blue_bg,
            "alpha_cutoff=0.5 checkerboard must keep opaque cells yellow and discard transparent cells to blue backdrop ({q_left:?}, {q_right:?})"
        );
    }

    #[test]
    fn omnidirectional_6_face_point_light_shadows_and_3_cascade_csm_cast_accurate_shadows() {
        use relic_core::{OrthographicCamera, PerspectiveCamera};

        use crate::{
            DEFAULT_SHADOW_BIAS, GpuContext, OffscreenTarget, ShadowAtlas, ShadowPass,
            csm_directional_matrices,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (128_u32, 128_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 2048);
        let shadow_pass = ShadowPass::new(&gpu.device);

        // 1) Single-tile Dual-Hemisphere Octahedral PointLight at (0, 1.5, 0) surrounded by 4 boxes
        //    at (+1.6, 1.0, 0), (-1.6, 1.0, 0), (0, 1.0, +1.6), (0, 1.0, -1.6).
        //    Top-down camera observes the floor: all 4 cardinal outward floor positions (±3.0)
        //    must be shadowed simultaneously while the 4 diagonal floor positions (±2.1, ±2.1)
        //    remain brightly illuminated!
        let top_cam = OrthographicCamera::new(5.0, 1.0, 0.1, 30.0).look_at_with_up(
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        let light_pos = Vec3::new(0.0, 1.5, 0.0);
        let light_far = 18.0;
        let mut pt_shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadow_pass.upload_octa_slot(&gpu.queue, 0, light_pos, light_far);
        pt_shadows[0] = atlas.octahedral_point_slot_descriptor(0, 1, light_pos, light_far, 0.003);

        let pt_lighting = SceneLighting {
            ambient_intensity: 0.02,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::point(light_pos, [1.0, 1.0, 1.0], 14.0, 16.0).with_point_shadow_slots(0),
            ],
            shadows: pt_shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        let mut floor_pass = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let mut box_pass = InstancedMeshPass::boxes(&gpu.device, formats, 8);
        let floor_inst = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(14.0, 1.0, 14.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.75)
        .unfogged()];
        let four_pillars = [
            InstanceData::box_at(
                Vec3::new(1.6, 0.9, 0.0),
                Vec3::new(0.8, 1.8, 0.9),
                Quat::IDENTITY,
                [0.4, 0.4, 0.4],
            )
            .unfogged(),
            InstanceData::box_at(
                Vec3::new(-1.6, 0.9, 0.0),
                Vec3::new(0.8, 1.8, 0.9),
                Quat::IDENTITY,
                [0.4, 0.4, 0.4],
            )
            .unfogged(),
            InstanceData::box_at(
                Vec3::new(0.0, 0.9, 1.6),
                Vec3::new(0.9, 1.8, 0.8),
                Quat::IDENTITY,
                [0.4, 0.4, 0.4],
            )
            .unfogged(),
            InstanceData::box_at(
                Vec3::new(0.0, 0.9, -1.6),
                Vec3::new(0.9, 1.8, 0.8),
                Quat::IDENTITY,
                [0.4, 0.4, 0.4],
            )
            .unfogged(),
        ];

        floor_pass.upload_lit(
            &gpu.device,
            &gpu.queue,
            &top_cam,
            &pt_lighting,
            atlas.view(),
            atlas.sampler(),
            &floor_inst,
        );
        box_pass.upload_lit(
            &gpu.device,
            &gpu.queue,
            &top_cam,
            &pt_lighting,
            atlas.view(),
            atlas.sampler(),
            &four_pillars,
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut spass = atlas.begin_pass(&mut enc);
            shadow_pass.bind_octa_pipeline(&mut spass);
            for hemi in 0..2 {
                atlas.set_tile_hemisphere_viewport(&mut spass, 0, 1, hemi);
                floor_pass.draw_shadow(&mut spass, shadow_pass.octa_slot_bind_group(0, hemi), 0..1);
                box_pass.draw_shadow(&mut spass, shadow_pass.octa_slot_bind_group(0, hemi), 0..4);
            }
        }
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            floor_pass.draw(&mut cpass);
        }
        gpu.queue.submit([enc.finish()]);
        let pt_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let sample_at = |rgba: &[u8], cam: &relic_core::Camera, world: Vec3| -> u8 {
            let [sx, sy] = cam
                .project_to_screen(world, w as f32, h as f32)
                .expect("point inside viewport");
            let x = (sx.floor() as i32).clamp(0, w as i32 - 1) as u32;
            let y = (sy.floor() as i32).clamp(0, h as i32 - 1) as u32;
            rgba[((y * w + x) * 4) as usize]
        };

        let diag_lit = sample_at(&pt_rgba, &top_cam, Vec3::new(2.1, 0.0, 2.1));
        for dir_pt in [
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(-3.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(0.0, 0.0, -3.0),
        ] {
            let s = sample_at(&pt_rgba, &top_cam, dir_pt);
            assert!(
                diag_lit > s + 55,
                "omnidirectional PointLight must cast shadow at {dir_pt:?} (shadowed={s}, diagonal_lit={diag_lit})"
            );
        }

        // 2) 3-Cascade CSM directional shadows: place one close caster (`z = -3.0`, cascade 0)
        //    and one far caster (`z = -18.0`, cascade 2) under an overhead sun `Vec3::Y`!
        let csm_cam = PerspectiveCamera::new(0.85, 1.0, 0.2, 60.0)
            .look_at(Vec3::new(0.0, 3.2, 2.0), Vec3::new(0.0, 0.0, -14.0));
        let (csm_mats, csm_splits) = csm_directional_matrices(Vec3::Y, &csm_cam, 3, 35.0, 0.6);
        let mut csm_shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        for (i, mat) in csm_mats.iter().copied().enumerate() {
            shadow_pass.upload_slot(&gpu.queue, i, mat);
            csm_shadows[i] = atlas.slot_descriptor(i, 3, mat, DEFAULT_SHADOW_BIAS);
        }
        let csm_lighting = SceneLighting {
            ambient_intensity: 0.05,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![
                GpuLight::directional(Vec3::Y, [1.0, 1.0, 1.0], 1.6).with_csm_shadow_slots(0, 3),
            ],
            shadows: csm_shadows,
            shadow_count: 3,
            shadow_atlas_size: atlas.size() as f32,
            csm_splits,
            ..SceneLighting::default()
        };
        let long_floor = [InstanceData::new(
            Vec3::new(0.0, 0.0, -16.0),
            Vec3::new(24.0, 1.0, 44.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.75)
        .unfogged()];
        let csm_casters = [
            InstanceData::box_at(
                Vec3::new(-0.9, 2.5, -3.5),
                Vec3::new(1.0, 0.4, 1.0),
                Quat::IDENTITY,
                [0.5, 0.5, 0.5],
            )
            .unfogged(),
            InstanceData::box_at(
                Vec3::new(-2.2, 3.5, -18.0),
                Vec3::new(2.2, 0.5, 2.2),
                Quat::IDENTITY,
                [0.5, 0.5, 0.5],
            )
            .unfogged(),
        ];

        floor_pass.upload_lit(
            &gpu.device,
            &gpu.queue,
            &csm_cam,
            &csm_lighting,
            atlas.view(),
            atlas.sampler(),
            &long_floor,
        );
        box_pass.upload_lit(
            &gpu.device,
            &gpu.queue,
            &csm_cam,
            &csm_lighting,
            atlas.view(),
            atlas.sampler(),
            &csm_casters,
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut spass = atlas.begin_pass(&mut enc);
            shadow_pass.bind_pipeline(&mut spass);
            for slot in 0..3 {
                atlas.set_tile_viewport(&mut spass, slot, 3);
                floor_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(slot), 0..1);
                box_pass.draw_shadow(&mut spass, shadow_pass.slot_bind_group(slot), 0..2);
            }
        }
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            floor_pass.draw(&mut cpass);
        }
        gpu.queue.submit([enc.finish()]);
        let csm_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

        let close_shadow = sample_at(&csm_rgba, &csm_cam, Vec3::new(-0.9, 0.0, -3.5));
        let close_open = sample_at(&csm_rgba, &csm_cam, Vec3::new(1.1, 0.0, -3.5));
        let far_shadow = sample_at(&csm_rgba, &csm_cam, Vec3::new(-2.2, 0.0, -18.0));
        let far_open = sample_at(&csm_rgba, &csm_cam, Vec3::new(2.2, 0.0, -18.0));
        assert!(
            close_open > close_shadow + 80,
            "cascade 0 must cast crisp close shadow (shadow={close_shadow}, open={close_open})"
        );
        assert!(
            far_open > far_shadow + 80,
            "cascade 2 must cast crisp far shadow (shadow={far_shadow}, open={far_open})"
        );
    }

    #[test]
    fn clearcoat_sheen_ao_map_and_alpha_cutout_shadows_render_expected_physics() {
        use relic_core::OrthographicCamera;

        use crate::{
            DEFAULT_SHADOW_BIAS, GpuContext, GpuFilterMode, GpuTexture2D, GpuTextureDesc,
            GpuWrapMode, MaterialBindGroup, OffscreenTarget, ShadowAtlas, ShadowPass,
            directional_shadow_matrix,
        };

        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (64_u32, 64_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 512);
        let shadow_pass = ShadowPass::new(&gpu.device);
        let cam = OrthographicCamera::new(1.5, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );

        let mut planes = InstancedMeshPass::planes(&gpu.device, formats, 4);

        // 1) Clearcoat specular peak under overhead directional light + top-down camera:
        //    dark matte base (`roughness = 0.9`) with `clearcoat = 1.0, cc_roughness = 0.05`
        //    must produce a much brighter on-axis specular reflection than `clearcoat = 0.0`.
        let overhead_key = SceneLighting {
            ambient_intensity: 0.0,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(Vec3::Y, [1.0, 1.0, 1.0], 0.45)],
            ..SceneLighting::default()
        };
        let render_plane_center = |pass_obj: &mut InstancedMeshPass,
                                   lighting: &SceneLighting,
                                   inst: InstanceData,
                                   bg: Option<&wgpu::BindGroup>|
         -> [u8; 3] {
            pass_obj.upload_lit(
                &gpu.device,
                &gpu.queue,
                &cam,
                lighting,
                atlas.dummy_view(),
                atlas.sampler(),
                &[inst],
            );
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                pass_obj.draw_styled(&mut cpass, MeshPipelineKey::OPAQUE, bg, 0..1);
            }
            gpu.queue.submit([enc.finish()]);
            let out = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
            let idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            [out[idx], out[idx + 1], out[idx + 2]]
        };

        let base_matte = InstanceData::new(
            Vec3::ZERO,
            Vec3::new(4.0, 1.0, 4.0),
            Quat::IDENTITY,
            [0.08, 0.08, 0.08],
        )
        .with_metallic(0.0)
        .with_roughness(0.92)
        .unfogged();
        let no_coat = render_plane_center(&mut planes, &overhead_key, base_matte, None);
        let with_coat = render_plane_center(
            &mut planes,
            &overhead_key,
            base_matte.with_clearcoat(1.0, 0.05),
            None,
        );
        assert!(
            with_coat[0] > no_coat[0] + 70,
            "clearcoat lacquer must add crisp specular reflection over matte base (no_coat={no_coat:?}, with_coat={with_coat:?})"
        );

        // 2) `ao_map` (`binding 5`): dark red-channel AO texture `[25, 255, 255, 255]` must darken
        //    ambient lighting when `ao_intensity = 1.0` compared to `ao_intensity = 0.0`!
        let dark_ao_tex =
            GpuTexture2D::solid_rgba8(&gpu.device, &gpu.queue, [25, 255, 255, 255], false);
        let ao_bg = MaterialBindGroup::from_physical_textures(
            planes.default_textures(),
            &gpu.device,
            None,
            None,
            None,
            None,
            Some(&dark_ao_tex),
        );
        let ambient_scene = SceneLighting {
            ambient_intensity: 0.9,
            environment_intensity: 0.5,
            rim_intensity: 0.0,
            lights: Vec::new(),
            ..SceneLighting::default()
        };
        let white_plane = InstanceData::new(
            Vec3::ZERO,
            Vec3::new(4.0, 1.0, 4.0),
            Quat::IDENTITY,
            [0.9, 0.9, 0.9],
        )
        .with_metallic(0.0)
        .with_roughness(0.6)
        .unfogged();
        let ao_full = render_plane_center(
            &mut planes,
            &ambient_scene,
            white_plane.with_ao_intensity(1.0),
            Some(&ao_bg),
        );
        let ao_off = render_plane_center(
            &mut planes,
            &ambient_scene,
            white_plane.with_ao_intensity(0.0),
            Some(&ao_bg),
        );
        assert!(
            ao_off[0] > ao_full[0] + 75,
            "red-channel ao_map must attenuate ambient/env lighting (ao_on={ao_full:?}, ao_off={ao_off:?})"
        );

        // 3) Alpha-cutout shadow casting (`ShadowPass::bind_cutout_pipeline` + `draw_shadow_cutout`):
        //    left half of overhead canopy has `alpha = 255` (casts shadow), right half has `alpha = 0`
        //    (discarded in cutout shadow pass -> floor underneath stays brightly lit!).
        let half_mask = GpuTexture2D::new(
            &gpu.device,
            &gpu.queue,
            GpuTextureDesc::srgb(2, 1)
                .with_filter(GpuFilterMode::Nearest)
                .with_wrap(GpuWrapMode::ClampToEdge),
            &[255, 255, 255, 255, 255, 255, 255, 0],
        );
        let half_mask_bg = MaterialBindGroup::from_textures(
            planes.default_textures(),
            &gpu.device,
            Some(&half_mask),
            None,
            None,
            None,
        );
        let sun_vp = directional_shadow_matrix(Vec3::Y, Vec3::ZERO, 6.0);
        shadow_pass.upload_slot(&gpu.queue, 0, sun_vp);
        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, sun_vp, DEFAULT_SHADOW_BIAS);
        let sun_lighting = SceneLighting {
            ambient_intensity: 0.04,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(Vec3::Y, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0)],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };
        // Canopy sits at `y = 7.0` (above the camera at `y = 6.0`, below the sun camera at `y = 12.0`,
        // so the camera views the floor directly while the sun projects the half-cutout shadow onto `y = 0`!).
        let floor_and_canopy = [
            white_plane,
            InstanceData::new(
                Vec3::new(0.0, 7.0, 0.0),
                Vec3::new(3.0, 1.0, 3.0),
                Quat::IDENTITY,
                [1.0, 1.0, 1.0],
            )
            .with_alpha_cutoff(0.5)
            .unfogged(),
        ];
        planes.upload_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &sun_lighting,
            atlas.view(),
            atlas.sampler(),
            &floor_and_canopy,
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut spass = atlas.begin_pass(&mut enc);
            atlas.set_tile_viewport(&mut spass, 0, 1);
            shadow_pass.bind_pipeline(&mut spass);
            planes.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
            shadow_pass.bind_cutout_pipeline(&mut spass, true);
            planes.draw_shadow_cutout(
                &mut spass,
                shadow_pass.slot_bind_group(0),
                Some(&half_mask_bg),
                1..2,
            );
        }
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            planes.draw_styled(&mut cpass, MeshPipelineKey::OPAQUE, None, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        let floor_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let left_floor = floor_rgba[((32 * w + 16) * 4) as usize];
        let right_floor = floor_rgba[((32 * w + 48) * 4) as usize];
        assert!(
            u16::from(right_floor) > u16::from(left_floor) + 80,
            "cutout shadow pass must cast shadow under opaque half ({left_floor}) and let light through discarded half ({right_floor})"
        );
    }
}
