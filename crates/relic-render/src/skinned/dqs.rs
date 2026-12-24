//! Compact Dual-Quaternion Skinning GPU uniform block ([`SkinnedDqsDrawUniforms`]) and draw
//! descriptor ([`SkinnedDqsDrawCall`]): uploads `64 × DualQuat` (`2,048` bytes = `32 B/bone`,
//! **50% of `Mat4` palette bandwidth**) alongside the standard `160`-byte PBR material parameters.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{DualQuat, Material, StandardMaterial};

use super::{MAX_GPU_JOINTS, SkinnedDrawUniforms, SkinnedFragmentProfile};
use crate::mesh::MeshPipelineKey;
use crate::mesh::instance_ext::{
    TRANSLUCENT_THICKNESS, pack_absorption, pack_alpha_cutoff, pack_anisotropy, pack_iridescence,
    pack_translucency,
};

/// Per-skinned-mesh Dual-Quaternion GPU uniform block holding [`MAX_GPU_JOINTS`] [`DualQuat`]s
/// (`2,048` B = `32 B/bone`, **50% of [`SkinnedDrawUniforms::joints`]**) and PBR surface
/// parameters (`2,208` bytes total, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinnedDqsDrawUniforms {
    /// Unit dual-quaternion palette (`DualQuat::from_mat4(joint_world * inverse_bind_matrix)`).
    pub joints: [DualQuat; MAX_GPU_JOINTS],
    /// **Linear** RGB base color in `xyz`; `w` = `metallic` (`0.0..=1.0`).
    pub color_metallic: [f32; 4],
    /// `[roughness, rim, opacity, normal_scale]`.
    pub material_params: [f32; 4],
    /// `[emissive, fog_weight, receive_shadow, 0.0]` (`emissive < 0.0` draws flat unlit).
    pub emissive_fog_shadow: [f32; 4],
    /// UV tiling and offset `[scale_x, scale_y, offset_x, offset_y]`.
    pub uv_transform: [f32; 4],
    /// Physical dielectric / coat parameters `[clearcoat, clearcoat_roughness, transmission, ior]`.
    pub physical_params: [f32; 4],
    /// Cloth / velvet sheen parameters `[sheen_r * sheen, sheen_g * sheen, sheen_b * sheen, sheen_roughness]`.
    pub sheen_params: [f32; 4],
    /// `[ao_intensity, alpha_cutoff, thickness, wetness]`.
    pub extra_params: [f32; 4],
    /// `xyz` = Beer–Lambert absorption coefficient per world unit, `w` = thin-film `iridescence`.
    pub volume_iridescence: [f32; 4],
    /// `xy` = `anisotropy × (cos, sin)`, `z` = thin-film IOR, `w` = thin-film thickness (nm).
    pub aniso_film: [f32; 4],
    /// Lightmap UV transform `[scale_u, scale_v, offset_u, offset_v]`.
    pub lightmap_transform: [f32; 4],
}

impl Default for SkinnedDqsDrawUniforms {
    fn default() -> Self {
        Self::new(&[], [1.0, 1.0, 1.0])
    }
}

impl SkinnedDqsDrawUniforms {
    /// Builds [`SkinnedDqsDrawUniforms`] from up to [`MAX_GPU_JOINTS`] joint [`DualQuat`]s
    /// (padding unused slots with [`DualQuat::IDENTITY`]) and a **linear** RGB base color.
    pub fn new(joint_dual_quats: &[DualQuat], linear_rgb: [f32; 3]) -> Self {
        let mut joints = [DualQuat::IDENTITY; MAX_GPU_JOINTS];
        let count = joint_dual_quats.len().min(MAX_GPU_JOINTS);
        joints[..count].copy_from_slice(&joint_dual_quats[..count]);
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

    /// Builds [`SkinnedDqsDrawUniforms`] directly from joint [`DualQuat`]s and a [`StandardMaterial`].
    pub fn from_standard_material(
        joint_dual_quats: &[DualQuat],
        material: &StandardMaterial,
    ) -> Self {
        let uniforms = Self::new(joint_dual_quats, material.color)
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

    /// Convenience constructor converting `joint_matrices` via [`DualQuat::from_mat4`].
    pub fn from_joint_matrices(joint_matrices: &[Mat4], material: &StandardMaterial) -> Self {
        let mut dq_stack = [DualQuat::IDENTITY; MAX_GPU_JOINTS];
        let count = joint_matrices.len().min(MAX_GPU_JOINTS);
        for (dst, &m) in dq_stack[..count].iter_mut().zip(&joint_matrices[..count]) {
            *dst = DualQuat::from_mat4(m);
        }
        Self::from_standard_material(&dq_stack[..count], material)
    }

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

    /// Configures a secondary dielectric lacquer clearcoat layer.
    #[inline]
    #[must_use]
    pub fn with_clearcoat(mut self, clearcoat: f32, clearcoat_roughness: f32) -> Self {
        self.physical_params[0] = clearcoat.clamp(0.0, 1.0);
        self.physical_params[1] = clearcoat_roughness.clamp(0.04, 1.0);
        self
    }

    /// Configures screen-space optical refractive transmission. Ends any [`Self::with_translucency`].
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

    /// Sets the world-space refraction ray thickness (`>= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_thickness(mut self, thickness: f32) -> Self {
        self.clear_translucency();
        self.extra_params[2] = thickness.max(0.0);
        self
    }

    /// Configures Charlie / Estevez grazing cloth sheen.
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

    /// Sets the alpha-mask cutout threshold (`0.0` disables discard).
    #[inline]
    #[must_use]
    pub fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.extra_params[1] = alpha_cutoff.clamp(0.0, 1.0);
        self
    }

    /// Sets the alpha-mask cutout threshold paired with a screen-space mip-coverage boost factor.
    #[inline]
    #[must_use]
    pub fn with_alpha_cutoff_and_mip_scale(mut self, cutoff: f32, mip_scale: f32) -> Self {
        self.extra_params[1] = pack_alpha_cutoff(cutoff, mip_scale);
        self
    }

    /// Sets Beer–Lambert volume absorption per world unit.
    #[inline]
    #[must_use]
    pub fn with_volume_absorption(mut self, absorption: [f32; 3]) -> Self {
        self.clear_translucency();
        self.volume_iridescence[..3].copy_from_slice(&pack_absorption(absorption));
        self
    }

    /// Configures thin-surface diffuse translucency per linear RGB channel.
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

    #[inline]
    fn clear_translucency(&mut self) {
        if self.extra_params[2] < 0.0 {
            self.extra_params[2] = 0.0;
            self.volume_iridescence[..3].fill(0.0);
        }
    }

    /// Configures anisotropic specular stretch along the rotated UV tangent.
    #[inline]
    #[must_use]
    pub fn with_anisotropy(mut self, anisotropy: f32, rotation: f32) -> Self {
        self.aniso_film[..2].copy_from_slice(&pack_anisotropy(anisotropy, rotation));
        self
    }

    /// Configures thin-film iridescence over the surface.
    #[inline]
    #[must_use]
    pub fn with_iridescence(mut self, iridescence: f32, ior: f32, thickness_nm: f32) -> Self {
        let [strength, ior, thickness_nm] = pack_iridescence(iridescence, ior, thickness_nm);
        self.volume_iridescence[3] = strength;
        self.aniso_film[2] = ior;
        self.aniso_film[3] = thickness_nm;
        self
    }

    /// Places the mesh's lightmap UVs inside the bound lightmap atlas (`uv * scale + offset`).
    #[inline]
    #[must_use]
    pub fn with_lightmap_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.lightmap_transform = [scale[0], scale[1], offset[0], offset[1]];
        self
    }
}

/// One per-frame Dual-Quaternion skinned mesh draw descriptor passed to
/// [`super::SkinnedMeshPass::prepare_dqs`] or [`super::SkinnedMeshPass::prepare_lit_dqs`].
#[derive(Clone, Debug)]
pub struct SkinnedDqsDrawCall<'a> {
    /// Identifier of a mesh previously uploaded via [`super::SkinnedMeshPass::upload_mesh`].
    pub mesh_id: u64,
    /// Per-character 64-bone [`DualQuat`] palette (`2,048` B) and PBR material parameters.
    pub uniforms: SkinnedDqsDrawUniforms,
    /// Blend mode, depth-write, and double-sided culling permutation.
    pub key: MeshPipelineKey,
    /// Optional `@group(1)` PBR material texture bind group (`None` uses [`crate::DefaultTextures`]).
    pub material_bg: Option<&'a wgpu::BindGroup>,
    /// Whether this draw casts depth into [`crate::ShadowAtlas`] tiles during [`super::SkinnedMeshPass::draw_shadow`].
    pub cast_shadow: bool,
}

impl<'a> SkinnedDqsDrawCall<'a> {
    /// Creates an opaque, shadow-casting Dual-Quaternion [`SkinnedDqsDrawCall`] for `mesh_id`.
    #[inline]
    pub fn new(mesh_id: u64, uniforms: SkinnedDqsDrawUniforms) -> Self {
        Self {
            mesh_id,
            uniforms,
            key: MeshPipelineKey::OPAQUE,
            material_bg: None,
            cast_shadow: true,
        }
    }

    /// Sets the blend, depth-write, and double-sided pipeline permutation key.
    #[inline]
    #[must_use]
    pub fn with_key(mut self, key: MeshPipelineKey) -> Self {
        self.key = key;
        self
    }

    /// Binds a custom `@group(1)` PBR material texture bind group.
    #[inline]
    #[must_use]
    pub fn with_material_bind_group(mut self, bind_group: &'a wgpu::BindGroup) -> Self {
        self.material_bg = Some(bind_group);
        self
    }

    /// Controls whether this draw participates in [`super::SkinnedMeshPass::draw_shadow`].
    #[inline]
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
}

/// Borrowed LBS or DQS uniform reference avoiding redundant `4,256`-byte / `2,208`-byte copies
/// during `Renderer` frame preparation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SkinnedUniformsRef<'a> {
    LinearBlend(&'a SkinnedDrawUniforms),
    DualQuaternion(&'a SkinnedDqsDrawUniforms),
}

/// Borrowed mixed-mode skinned draw record consumed by [`super::SkinnedMeshPass`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SkinnedBatchDraw<'a> {
    pub(crate) mesh_id: u64,
    pub(crate) uniforms: SkinnedUniformsRef<'a>,
    pub(crate) key: MeshPipelineKey,
    pub(crate) material_bg: Option<&'a wgpu::BindGroup>,
    pub(crate) cast_shadow: bool,
}
