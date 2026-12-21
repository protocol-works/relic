//! Per-skinned-mesh GPU uniform block ([`SkinnedDrawUniforms`]) holding 64 joint matrices and
//! Cook-Torrance GGX PBR surface parameters.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Material, StandardMaterial};

use super::MAX_GPU_JOINTS;
use crate::mesh::MeshPipelineKey;
use crate::mesh::instance_ext::{
    TRANSLUCENT_THICKNESS, pack_absorption, pack_alpha_cutoff, pack_anisotropy, pack_iridescence,
    pack_translucency,
};

/// Internal fragment entry-point permutation selected automatically per skinned draw from its
/// [`SkinnedDrawUniforms`] and [`MeshPipelineKey`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SkinnedFragmentProfile {
    /// General skinned fragment shader (`fs_main`): supports alpha-cutout `discard` /
    /// alpha-to-coverage, full physical lobes, `mat_skip`, and uniform `emissive < 0.0` early-out.
    #[default]
    Full = 0,
    /// Solid (`alpha_cutoff == 0.0`) physical skinned fragment shader (`fs_solid_physical`):
    /// omits `discard` so hardware Early-Z and TBDR LRZ writes stay active on opaque coated, wet,
    /// sheen, translucent, or refractive skinned meshes.
    PhysicalSolid = 1,
    /// Solid (`alpha_cutoff == 0.0`) isotropic `StandardMaterial` skinned fragment shader
    /// (`fs_lean_solid`): omits `discard` (hardware Early-Z + TBDR LRZ writes) and shades with the
    /// `17`-float `LeanBrdfSurface` without `transmission_grab` or extended physical lobes.
    LeanSolid = 2,
    /// Solid (`alpha_cutoff == 0.0`) unlit (`emissive < 0.0`) skinned fragment shader
    /// (`fs_unlit_solid`): omits `discard` (hardware Early-Z + TBDR LRZ writes), reads only
    /// `albedo_tex` when bound, and skips normals, lightmaps, IBL, shadows, and dynamic lights.
    UnlitSolid = 3,
    /// Multisample alpha-to-coverage (`key.covers(samples)`) skinned fragment shader
    /// (`fs_coverage`): boosts cutout alpha by mip level, sharpens across one pixel via `fwidth`,
    /// early-discards completely empty (`<= 0.0`) fragments, and drives hardware MSAA sample
    /// coverage for anti-aliased cutout silhouettes.
    Coverage = 4,
}

impl SkinnedFragmentProfile {
    pub(crate) const COUNT: usize = 5;

    #[inline]
    pub(crate) const fn entry_point(self) -> &'static str {
        match self {
            Self::Full => "fs_main",
            Self::PhysicalSolid => "fs_solid_physical",
            Self::LeanSolid => "fs_lean_solid",
            Self::UnlitSolid => "fs_unlit_solid",
            Self::Coverage => "fs_coverage",
        }
    }

    #[inline]
    pub(crate) fn from_standard_material(
        material: &StandardMaterial,
        key: MeshPipelineKey,
        samples: u32,
    ) -> Self {
        SkinnedDrawUniforms::from_standard_material(&[], material)
            .fragment_profile_for(key, samples)
    }
}

/// Per-skinned-mesh GPU uniform block holding [`MAX_GPU_JOINTS`] `4 × 4` joint matrices and PBR
/// surface parameters (4,256 bytes, 16-byte aligned, well below WebGPU's `16,384`-byte limit).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinnedDrawUniforms {
    /// Column-major `4 × 4` joint matrices (`joint_world * inverse_bind_matrix` per bone).
    pub joints: [[[f32; 4]; 4]; MAX_GPU_JOINTS],
    /// **Linear** RGB base color in `xyz`; `w` = `metallic` (`0.0..=1.0`).
    pub color_metallic: [f32; 4],
    /// `[roughness, rim, opacity, normal_scale]`.
    pub material_params: [f32; 4],
    /// `[emissive, fog_weight, receive_shadow, 0.0]` (`emissive < 0.0` draws flat unlit).
    pub emissive_fog_shadow: [f32; 4],
    /// UV tiling and offset `[scale_x, scale_y, offset_x, offset_y]`.
    pub uv_transform: [f32; 4],
    /// Physical dielectric / coat parameters `[clearcoat, clearcoat_roughness, transmission, ior]`
    /// (default `[0.0, 0.08, 0.0, 1.5]`).
    pub physical_params: [f32; 4],
    /// Cloth / velvet sheen parameters `[sheen_r * sheen, sheen_g * sheen, sheen_b * sheen, sheen_roughness]`
    /// (default `[0.0, 0.0, 0.0, 0.5]`).
    pub sheen_params: [f32; 4],
    /// `[ao_intensity, alpha_cutoff, thickness, wetness]` (default `[1.0, 0.0, 0.5, 0.0]`).
    pub extra_params: [f32; 4],
    /// `xyz` = Beer–Lambert absorption coefficient per world unit of the transmissive volume,
    /// `w` = thin-film `iridescence` strength (default all zero).
    pub volume_iridescence: [f32; 4],
    /// `xy` = `anisotropy × (cos, sin)` of the anisotropy rotation, `z` = thin-film index of
    /// refraction, `w` = thin-film thickness in nanometres (default `[0.0, 0.0, 1.3, 400.0]`).
    pub aniso_film: [f32; 4],
    /// Lightmap UV transform `[scale_u, scale_v, offset_u, offset_v]` (default
    /// `[1.0, 1.0, 0.0, 0.0]`).
    pub lightmap_transform: [f32; 4],
}

impl Default for SkinnedDrawUniforms {
    fn default() -> Self {
        Self::new(&[], [1.0, 1.0, 1.0])
    }
}

impl SkinnedDrawUniforms {
    /// Builds [`SkinnedDrawUniforms`] from up to [`MAX_GPU_JOINTS`] joint matrices (padding unused
    /// slots with [`Mat4::IDENTITY`]) and a **linear** RGB base color.
    pub fn new(joint_matrices: &[Mat4], linear_rgb: [f32; 3]) -> Self {
        let ident = Mat4::IDENTITY.to_cols_array_2d();
        let mut joints = [ident; MAX_GPU_JOINTS];
        let count = joint_matrices.len().min(MAX_GPU_JOINTS);
        for (dst, src) in joints[..count].iter_mut().zip(&joint_matrices[..count]) {
            *dst = src.to_cols_array_2d();
        }
        Self {
            joints,
            color_metallic: [linear_rgb[0], linear_rgb[1], linear_rgb[2], 0.1],
            material_params: [0.38, 0.25, 1.0, 0.0],
            emissive_fog_shadow: [0.0, 1.0, 1.0, 0.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            physical_params: [0.0, 0.08, 0.0, 1.5],
            sheen_params: [0.0, 0.0, 0.0, 0.5],
            extra_params: [1.0, 0.0, 0.5, 0.0],
            volume_iridescence: [0.0; 4],
            aniso_film: [0.0, 0.0, 1.3, 400.0],
            lightmap_transform: [1.0, 1.0, 0.0, 0.0],
        }
    }

    /// Builds [`SkinnedDrawUniforms`] directly from joint matrices and a [`StandardMaterial`].
    pub fn from_standard_material(joint_matrices: &[Mat4], material: &StandardMaterial) -> Self {
        let uniforms = Self::new(joint_matrices, material.color)
            .with_material(Material::from(*material))
            .with_opacity(material.opacity)
            .with_normal_scale(if material.normal_map.is_some() {
                material.normal_scale
            } else {
                0.0
            })
            .with_uv_transform(material.uv_scale, material.uv_offset)
            .with_clearcoat(material.clearcoat, material.clearcoat_roughness)
            .with_transmission(material.transmission, material.ior, material.thickness)
            .with_sheen(
                material.sheen,
                material.sheen_roughness,
                material.sheen_color,
            )
            .with_ao_intensity(material.ao_intensity)
            .with_alpha_cutoff_and_mip_scale(
                material.alpha_cutoff,
                material.effective_alpha_mip_scale(),
            )
            .with_volume_absorption(material.attenuation_coefficient())
            .with_anisotropy(material.anisotropy, material.anisotropy_rotation)
            .with_iridescence(
                material.iridescence,
                material.iridescence_ior,
                material.iridescence_thickness(),
            )
            .with_translucency(material.translucency_through())
            .with_wetness(material.wetness);
        if material.emissive < 0.0 {
            uniforms.emissive()
        } else {
            uniforms
        }
    }

    /// Whether any extended physical lobe (`clearcoat`, refractive `transmission`, thin-surface
    /// `translucency`, `wetness`, `iridescence`, `sheen`, or `anisotropy`) is active on this draw.
    #[inline]
    pub(crate) fn has_extended_physical_lobes(&self) -> bool {
        self.physical_params[0] > 1.0e-4
            || self.physical_params[2] > 1.0e-4
            || self.extra_params[2] < 0.0
            || self.extra_params[3] > 1.0e-4
            || self.volume_iridescence[3] > 1.0e-4
            || self.sheen_params[0]
                .max(self.sheen_params[1])
                .max(self.sheen_params[2])
                > 1.0e-4
            || self.aniso_film[0].abs().max(self.aniso_film[1].abs()) > 1.0e-4
    }

    /// Selects the specialized `discard`-free solid, hard-discard cutout, or multisample
    /// alpha-to-coverage fragment entry point for `(key, samples)`.
    #[inline]
    pub(crate) fn fragment_profile_for(
        &self,
        key: MeshPipelineKey,
        samples: u32,
    ) -> SkinnedFragmentProfile {
        if key.covers(samples) {
            SkinnedFragmentProfile::Coverage
        } else if key.alpha_to_coverage || self.extra_params[1] != 0.0 {
            SkinnedFragmentProfile::Full
        } else if self.emissive_fog_shadow[0] < 0.0 {
            SkinnedFragmentProfile::UnlitSolid
        } else if !self.has_extended_physical_lobes() {
            SkinnedFragmentProfile::LeanSolid
        } else {
            SkinnedFragmentProfile::PhysicalSolid
        }
    }

    /// Selects the specialized fragment entry point for `key` on a single-sample (`1×`) target.
    #[cfg(test)]
    #[inline]
    pub(crate) fn fragment_profile(&self, key: MeshPipelineKey) -> SkinnedFragmentProfile {
        self.fragment_profile_for(key, 1)
    }

    /// Applies a [`Material`] (`color`, `metallic`, `roughness`, `emissive`, `rim`).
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
        self.emissive_fog_shadow[0] = material.emissive.max(0.0);
        self.with_wetness(material.wetness)
    }

    /// Sets surface wetness / puddle saturation (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_wetness(mut self, wetness: f32) -> Self {
        self.extra_params[3] = if wetness.is_finite() {
            wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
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

    /// Sets grazing-angle Fresnel rim strength (`0.0..=2.0`).
    #[inline]
    #[must_use]
    pub fn with_rim(mut self, rim: f32) -> Self {
        self.material_params[1] = rim.clamp(0.0, 2.0);
        self
    }

    /// Sets surface opacity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.material_params[2] = opacity.clamp(0.0, 1.0);
        self
    }

    /// Sets tangent-space normal-map scale (`0.0` disables perturbation).
    #[inline]
    #[must_use]
    pub fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        self.material_params[3] = normal_scale;
        self
    }

    /// Sets UV tiling `scale` and `offset`.
    #[inline]
    #[must_use]
    pub fn with_uv_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.uv_transform = [scale[0], scale[1], offset[0], offset[1]];
        self
    }

    /// Controls whether this skinned mesh receives PCF shadows from shadow-casting lights.
    #[inline]
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.emissive_fog_shadow[2] = if receive_shadow { 1.0 } else { 0.0 };
        self
    }

    /// Draws flat unlit at full base color.
    #[inline]
    #[must_use]
    pub fn emissive(mut self) -> Self {
        self.emissive_fog_shadow[0] = -1.0;
        self
    }

    /// Adds self-illumination / glow boost (`>= 0.0`). Ignored if flat [`Self::emissive`].
    #[inline]
    #[must_use]
    pub fn with_glow(mut self, glow: f32) -> Self {
        if self.emissive_fog_shadow[0] >= 0.0 {
            self.emissive_fog_shadow[0] = glow.max(0.0);
        }
        self
    }

    /// Excludes this skinned mesh from distance fog.
    #[inline]
    #[must_use]
    pub fn unfogged(mut self) -> Self {
        self.emissive_fog_shadow[1] = 0.0;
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
        self.physical_params[2] = transmission.clamp(0.0, 1.0);
        self.physical_params[3] = ior.clamp(1.0, 2.5);
        self.extra_params[2] = thickness.max(0.0);
        self
    }

    /// Sets the dielectric index of refraction (`1.0..=2.5`).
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
        self.extra_params[2] = thickness.max(0.0);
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

    /// Sets the red-channel ambient occlusion map blend strength (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_ao_intensity(mut self, ao_intensity: f32) -> Self {
        self.extra_params[0] = ao_intensity.clamp(0.0, 1.0);
        self
    }

    /// Sets the alpha-mask cutout threshold (`0.0` disables discard; `> 0.0` discards fragments
    /// with `alpha < alpha_cutoff`).
    #[inline]
    #[must_use]
    pub fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.extra_params[1] = alpha_cutoff.clamp(0.0, 1.0);
        self
    }

    /// Sets the alpha-mask cutout threshold (`0.0..=1.0`) paired with a screen-space mip-coverage
    /// boost factor (`0.0..=2.0`; see [`relic_core::StandardMaterial::with_alpha_mip_scale`]).
    #[inline]
    #[must_use]
    pub fn with_alpha_cutoff_and_mip_scale(mut self, cutoff: f32, mip_scale: f32) -> Self {
        self.extra_params[1] = pack_alpha_cutoff(cutoff, mip_scale);
        self
    }

    /// Makes the transmissive volume absorb light with the Beer–Lambert coefficient
    /// `absorption` per world unit and colour channel; zero keeps it clear. Ends any
    /// [`Self::with_translucency`].
    #[inline]
    #[must_use]
    pub fn with_volume_absorption(mut self, absorption: [f32; 3]) -> Self {
        self.clear_translucency();
        self.volume_iridescence[..3].copy_from_slice(&pack_absorption(absorption));
        self
    }

    /// Makes the mesh a thin translucent surface that lets `through` of the diffuse light cross
    /// it per **linear** RGB channel (see [`crate::InstanceData::with_translucency`], whose
    /// caveats apply); all zero keeps it opaque.
    #[inline]
    #[must_use]
    pub fn with_translucency(mut self, through: [f32; 3]) -> Self {
        let through = pack_translucency(through);
        if through.iter().any(|share| *share > 0.0) {
            self.physical_params[2] = 0.0;
            self.volume_iridescence[..3].copy_from_slice(&through);
            self.extra_params[2] = TRANSLUCENT_THICKNESS;
        }
        self
    }

    /// Turns a translucent mesh back into a clear, zero-thickness volume, so the volume builders
    /// never read translucency as absorption or a negative thickness.
    #[inline]
    fn clear_translucency(&mut self) {
        if self.extra_params[2] < 0.0 {
            self.extra_params[2] = 0.0;
            self.volume_iridescence[..3].fill(0.0);
        }
    }

    /// Stretches the specular highlight by `anisotropy` (`0.0..=1.0`) along the UV tangent
    /// turned `rotation` radians counter-clockwise.
    #[inline]
    #[must_use]
    pub fn with_anisotropy(mut self, anisotropy: f32, rotation: f32) -> Self {
        self.aniso_film[..2].copy_from_slice(&pack_anisotropy(anisotropy, rotation));
        self
    }

    /// Lays a thin film of strength `iridescence` (`0.0..=1.0`), index of refraction `ior`
    /// (`1.0..=2.5`), and `thickness_nm` nanometres over the surface.
    #[inline]
    #[must_use]
    pub fn with_iridescence(mut self, iridescence: f32, ior: f32, thickness_nm: f32) -> Self {
        let [strength, ior, thickness_nm] = pack_iridescence(iridescence, ior, thickness_nm);
        self.volume_iridescence[3] = strength;
        self.aniso_film[2] = ior;
        self.aniso_film[3] = thickness_nm;
        self
    }
}
