//! 4-bone linear-blend GPU skeletal skinning pass ([`SkinnedMeshPass`]) with full multi-light
//! Cook-Torrance GGX PBR shading (`MAX_LIGHTS = 128`), 9-tap PCF shadow receiving, 4-slot material
//! textures, dynamic morph-target vertex updates, and a depth-only skinned shadow-caster pipeline.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]:
//! scene lighting (`~8.6 KiB` at `@group(0)`) and per-character 64-bone joint palettes (`4,160 B`
//! pooled at `@group(2)`) stay strictly within the `16 KiB` portable uniform-buffer limit with zero
//! storage buffers.

mod lightmap;
mod shaders;
mod shadow_shader;

use crate::mesh::instance_ext::{
    TRANSLUCENT_THICKNESS, pack_absorption, pack_anisotropy, pack_iridescence, pack_translucency,
};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use relic_core::{Camera, Material, MeshData, StandardMaterial};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::IblEnvironment;
use crate::irradiance_volume::LitFrameBindings;
use crate::mesh::{
    Lighting, MeshPipelineKey, MeshUniforms, SceneBindGroupKey, SceneLighting, SharedMeshResources,
};
use crate::shadow::{MAX_SHADOW_MAPS, OctaShadowSlotUniforms};
use crate::texture::DefaultTextures;

/// Maximum number of skeletal joint matrices supported per [`SkinnedMeshPass`] draw (`64`).
pub const MAX_GPU_JOINTS: usize = 64;

/// GPU vertex format for 4-bone linear-blend skeletal skinning (48 bytes = `3 × 16` B,
/// 16-byte aligned).
///
/// Attribute layout:
/// * `@location(0)` `Float32x3`: bind-space position (`12 B`)
/// * `@location(1)` `Float32x3`: bind-space normal (`12 B`)
/// * `@location(2)` `Float32x2`: texture UV (`8 B`)
/// * `@location(3)` `Uint16x4`: 4 bone indices in `0..MAX_GPU_JOINTS` (`8 B`)
/// * `@location(4)` `Unorm16x4`: 4 normalized bone weights unpacking to `vec4<f32>` in `[0..=1]` (`8 B`)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSkinVertex {
    /// Bind-space vertex position (`Float32x3`).
    pub pos: [f32; 3],
    /// Bind-space vertex normal (`Float32x3`).
    pub normal: [f32; 3],
    /// Surface UV coordinates (`Float32x2`).
    pub uv: [f32; 2],
    /// Four skeletal joint indices (`Uint16x4`, clamped to `0..64` in the vertex shader).
    pub joints: [u16; 4],
    /// Four quantized normalized blend weights (`Unorm16x4`, `65535 == 1.0`).
    pub weights: [u16; 4],
}

impl GpuSkinVertex {
    /// Constructs a [`GpuSkinVertex`], normalizing non-negative `weights` and quantizing them to
    /// `Unorm16x4` so the four quantized `u16` components sum cleanly to `65535` (`1.0`).
    pub fn new(
        pos: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        joints: [u16; 4],
        weights: [f32; 4],
    ) -> Self {
        Self {
            pos,
            normal,
            uv,
            joints,
            weights: quantize_weights_unorm16(weights),
        }
    }

    /// Constructs a [`GpuSkinVertex`] from pre-quantized `Unorm16x4` `weights`.
    #[inline]
    pub const fn from_raw_weights(
        pos: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        joints: [u16; 4],
        weights: [u16; 4],
    ) -> Self {
        Self {
            pos,
            normal,
            uv,
            joints,
            weights,
        }
    }

    /// Converts a [`MeshData`] (base or morph-target-deformed) and parallel `joints` / `weights`
    /// slices into a GPU-ready `Vec<GpuSkinVertex>`.
    ///
    /// Missing trailing entries in `joints` or `weights` fall back to joint `0` with weight `1.0`.
    pub fn from_mesh_data(mesh: &MeshData, joints: &[[u16; 4]], weights: &[[f32; 4]]) -> Vec<Self> {
        mesh.vertices
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let j = joints.get(i).copied().unwrap_or([0, 0, 0, 0]);
                let w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                Self::new(v.pos, v.normal, v.uv, j, w)
            })
            .collect()
    }

    /// Unpacks [`Self::weights`] back to floating-point `[0.0..=1.0]` values.
    #[inline]
    pub fn normalized_weights(&self) -> [f32; 4] {
        const INV: f32 = 1.0 / 65535.0;
        [
            f32::from(self.weights[0]) * INV,
            f32::from(self.weights[1]) * INV,
            f32::from(self.weights[2]) * INV,
            f32::from(self.weights[3]) * INV,
        ]
    }
}

fn quantize_weights_unorm16(weights: [f32; 4]) -> [u16; 4] {
    let clamped = [
        if weights[0].is_finite() {
            weights[0].max(0.0)
        } else {
            0.0
        },
        if weights[1].is_finite() {
            weights[1].max(0.0)
        } else {
            0.0
        },
        if weights[2].is_finite() {
            weights[2].max(0.0)
        } else {
            0.0
        },
        if weights[3].is_finite() {
            weights[3].max(0.0)
        } else {
            0.0
        },
    ];
    let sum = clamped[0] + clamped[1] + clamped[2] + clamped[3];
    if sum <= 1e-6 {
        return [u16::MAX, 0, 0, 0];
    }
    let inv = 1.0 / sum;
    let mut q = [0_u16; 4];
    let mut max_idx = 0_usize;
    let mut max_val = -1.0_f32;
    let mut total = 0_i32;
    for i in 0..4 {
        let norm = clamped[i] * inv;
        if norm > max_val {
            max_val = norm;
            max_idx = i;
        }
        let qi = (norm * 65535.0).round().clamp(0.0, 65535.0) as u16;
        q[i] = qi;
        total += i32::from(qi);
    }
    let adjusted = (i32::from(q[max_idx]) + (65535 - total)).clamp(0, 65535) as u16;
    q[max_idx] = adjusted;
    q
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
        Self::new(joint_matrices, material.color)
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
            .with_wetness(material.wetness)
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
        self.extra_params[1] = crate::mesh::instance_ext::pack_alpha_cutoff(cutoff, mip_scale);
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

/// One per-frame skinned mesh draw descriptor passed to [`SkinnedMeshPass::prepare`] or
/// [`SkinnedMeshPass::prepare_lit`].
#[derive(Clone, Debug)]
pub struct SkinnedDrawCall<'a> {
    /// Identifier of a mesh previously uploaded via [`SkinnedMeshPass::upload_mesh`].
    pub mesh_id: u64,
    /// Per-character 64-bone joint palette and PBR material parameters.
    pub uniforms: SkinnedDrawUniforms,
    /// Blend mode, depth-write, and double-sided culling permutation.
    pub key: MeshPipelineKey,
    /// Optional `@group(1)` PBR material texture bind group (`None` uses [`DefaultTextures`]).
    pub material_bg: Option<&'a wgpu::BindGroup>,
    /// Whether this draw casts depth into [`crate::ShadowAtlas`] tiles during [`SkinnedMeshPass::draw_shadow`].
    pub cast_shadow: bool,
}

impl<'a> SkinnedDrawCall<'a> {
    /// Creates an opaque, shadow-casting [`SkinnedDrawCall`] for `mesh_id`.
    #[inline]
    pub fn new(mesh_id: u64, uniforms: SkinnedDrawUniforms) -> Self {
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

    /// Controls whether this draw participates in [`SkinnedMeshPass::draw_shadow`].
    #[inline]
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SkinnedShadowLightUniforms {
    view_proj: [[f32; 4]; 4],
}

pub(crate) const SKIN_VERTEX_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x2,
    3 => Uint16x4,
    4 => Unorm16x4
];

#[derive(Debug)]
struct CachedSkinnedMesh {
    vertex_buf: wgpu::Buffer,
    vertex_capacity: usize,
    index_buf: wgpu::Buffer,
    index_count: u32,
    /// Lightmap UV stream, present once [`SkinnedMeshPass::ensure_lightmap_uvs`] was called
    /// for this mesh.
    lightmap_uv_buf: Option<wgpu::Buffer>,
}

#[derive(Debug)]
struct PooledSkinSlot {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

#[derive(Debug)]
struct PreparedSkinDraw {
    mesh_id: u64,
    key: MeshPipelineKey,
    pool_slot: usize,
    material_bg: Option<wgpu::BindGroup>,
    cast_shadow: bool,
}

/// Renders 4-bone linear-blend skeletal [`GpuSkinVertex`] meshes with full Cook-Torrance GGX PBR
/// shading, 128 dynamic lights, 9-tap PCF shadow receiving, pooled per-character joint uniform
/// buffers, dynamic vertex updates (for morph targets), and live animated PCF shadow casting into
/// [`crate::ShadowAtlas`] tiles.
#[derive(Debug)]
pub struct SkinnedMeshPass {
    device: wgpu::Device,
    formats: TargetFormats,
    pipeline_layout: wgpu::PipelineLayout,
    shadow_pl: wgpu::PipelineLayout,
    octa_shadow_pl: wgpu::PipelineLayout,
    shader: OnceLock<wgpu::ShaderModule>,
    shadow_shader: OnceLock<wgpu::ShaderModule>,
    octa_shadow_shader: OnceLock<wgpu::ShaderModule>,
    pipelines: [OnceLock<wgpu::RenderPipeline>; 12],
    shadow_pipeline: OnceLock<wgpu::RenderPipeline>,
    octa_shadow_pipeline: OnceLock<wgpu::RenderPipeline>,
    shared: Arc<SharedMeshResources>,
    skin_bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    default_scene_bg: OnceLock<wgpu::BindGroup>,
    cached_lit_scene_bg: Option<(SceneBindGroupKey, wgpu::BindGroup)>,
    use_lit_scene_bg: bool,
    frame: LitFrameBindings,
    shadow_slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    shadow_slot_bgs: [wgpu::BindGroup; MAX_SHADOW_MAPS],
    octa_shadow_slot_buffers: [[wgpu::Buffer; 2]; MAX_SHADOW_MAPS],
    octa_shadow_slot_bgs: [[wgpu::BindGroup; 2]; MAX_SHADOW_MAPS],
    meshes: HashMap<u64, CachedSkinnedMesh>,
    draw_pool: Vec<PooledSkinSlot>,
    prepared: Vec<PreparedSkinDraw>,
}

impl SkinnedMeshPass {
    /// Creates a skinned-mesh pass targeting `formats`.
    ///
    /// Shader modules and the 12 blend/depth/cull PBR pipeline permutations (plus the depth-only
    /// skinned shadow-caster pipeline) are compiled lazily on first draw so scenes without skinned
    /// meshes incur zero skinned shader/pipeline startup cost.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        Self::with_shared_resources(device, formats, Arc::new(SharedMeshResources::new(device)))
    }

    pub(crate) fn with_shared_resources(
        device: &wgpu::Device,
        formats: TargetFormats,
        shared: Arc<SharedMeshResources>,
    ) -> Self {
        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skinned-draw-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skinned-mesh-pl"),
            bind_group_layouts: &[
                Some(&shared.scene_bgl),
                Some(&shared.defaults.layout),
                Some(&skin_bgl),
            ],
            immediate_size: 0,
        });

        let shadow_light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skinned-shadow-light-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skinned-shadow-pl"),
            bind_group_layouts: &[Some(&shadow_light_bgl), Some(&skin_bgl)],
            immediate_size: 0,
        });
        let octa_shadow_light_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-skinned-octa-shadow-light-bgl"),
                entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
            });
        let octa_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skinned-octa-shadow-pl"),
            bind_group_layouts: &[Some(&octa_shadow_light_bgl), Some(&skin_bgl)],
            immediate_size: 0,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-scene-ub"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadow_slot_buffers = std::array::from_fn(|i| {
            let label = format!("relic-skinned-shadow-slot-ub-{i}");
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&label),
                contents: bytemuck::bytes_of(&SkinnedShadowLightUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let shadow_slot_bgs = std::array::from_fn(|i| {
            let label = format!("relic-skinned-shadow-slot-bg-{i}");
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&label),
                layout: &shadow_light_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_slot_buffers[i].as_entire_binding(),
                }],
            })
        });

        let (octa_shadow_slot_buffers, octa_shadow_slot_bgs) =
            shadow_shader::create_octa_slot_bindings(device, &octa_shadow_light_bgl);

        Self {
            device: device.clone(),
            formats,
            pipeline_layout,
            shadow_pl,
            octa_shadow_pl,
            shader: OnceLock::new(),
            shadow_shader: OnceLock::new(),
            octa_shadow_shader: OnceLock::new(),
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            shadow_pipeline: OnceLock::new(),
            octa_shadow_pipeline: OnceLock::new(),
            shared,
            skin_bgl,
            uniform_buf,
            default_scene_bg: OnceLock::new(),
            cached_lit_scene_bg: None,
            use_lit_scene_bg: false,
            frame: LitFrameBindings::default(),
            shadow_slot_buffers,
            shadow_slot_bgs,
            octa_shadow_slot_buffers,
            octa_shadow_slot_bgs,
            meshes: HashMap::new(),
            draw_pool: Vec::new(),
            prepared: Vec::new(),
        }
    }

    fn default_scene_bg(&self) -> &wgpu::BindGroup {
        self.default_scene_bg.get_or_init(|| {
            self.shared
                .create_default_scene_bg("relic-skinned-default-scene-bg", &self.uniform_buf)
        })
    }

    /// Number of lazily-compiled render pipelines (out of 12 PBR permutations + 1 shadow pipeline).
    #[inline]
    pub fn compiled_pipeline_count(&self) -> usize {
        self.pipelines.iter().filter(|p| p.get().is_some()).count()
            + usize::from(self.shadow_pipeline.get().is_some())
    }

    fn vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 1] {
        [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_VERTEX_ATTRS,
        })]
    }

    fn pbr_shader(&self) -> &wgpu::ShaderModule {
        self.shader.get_or_init(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("relic-skinned-mesh-shader"),
                    source: wgpu::ShaderSource::Wgsl(shaders::build_skinned_wgsl().into()),
                })
        })
    }

    fn pipeline(&self, key: MeshPipelineKey) -> &wgpu::RenderPipeline {
        self.pipelines[key.index()].get_or_init(|| {
            let shader = self.pbr_shader();
            let buffers = lightmap::lit_vertex_buffers();
            let compare = wgpu::CompareFunction::LessEqual;
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-skinned-mesh-pipeline"),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &color_target(self.formats.color, key.blend.to_blend_state()),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: self.formats.depth_state(key.depth_write, compare),
                    multisample: self.formats.multisample(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn shadow_pipeline(&self) -> &wgpu::RenderPipeline {
        self.shadow_pipeline.get_or_init(|| {
            let shadow_shader = self.shadow_shader.get_or_init(|| {
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-skinned-shadow-shader"),
                        source: wgpu::ShaderSource::Wgsl(shadow_shader::SKINNED_SHADOW_WGSL.into()),
                    })
            });
            let buffers = Self::vertex_buffers();
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("relic-skinned-shadow-pipeline"),
                    layout: Some(&self.shadow_pl),
                    vertex: wgpu::VertexState {
                        module: shadow_shader,
                        entry_point: Some("vs_shadow"),
                        compilation_options: Default::default(),
                        buffers: &buffers,
                    },
                    fragment: None,
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState {
                            constant: 2,
                            slope_scale: 2.0,
                            clamp: 0.0,
                        },
                    }),
                    multisample: wgpu::MultisampleState {
                        count: 1,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    fn octa_shadow_pipeline(&self) -> &wgpu::RenderPipeline {
        self.octa_shadow_pipeline.get_or_init(|| {
            let shader = self.octa_shadow_shader.get_or_init(|| {
                self.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("relic-skinned-octa-shadow-shader"),
                        source: wgpu::ShaderSource::Wgsl(
                            shadow_shader::SKINNED_OCTA_SHADOW_WGSL.into(),
                        ),
                    })
            });
            let buffers = Self::vertex_buffers();
            shadow_shader::create_octa_shadow_pipeline(
                &self.device,
                &self.octa_shadow_pl,
                shader,
                &buffers,
            )
        })
    }

    /// Target attachment formats this pass compiles pipelines for.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Shared `@group(1)` [`DefaultTextures`] owned by this pass.
    #[inline]
    pub fn default_textures(&self) -> &DefaultTextures {
        &self.shared.defaults
    }

    /// Number of skinned meshes currently cached on the GPU.
    #[inline]
    pub fn cached_mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Whether `mesh_id` is currently uploaded in the GPU mesh cache.
    #[inline]
    pub fn has_mesh(&self, mesh_id: u64) -> bool {
        self.meshes.contains_key(&mesh_id)
    }

    /// Number of pooled per-character [`SkinnedDrawUniforms`] buffers currently allocated.
    #[inline]
    pub fn pool_capacity(&self) -> usize {
        self.draw_pool.len()
    }

    /// Number of skinned draws prepared for the current frame.
    #[inline]
    pub fn prepared_count(&self) -> usize {
        self.prepared.len()
    }

    /// Uploads or replaces the GPU vertex (`VERTEX | COPY_DST`) and `u16` index buffers for
    /// `mesh_id`. A replaced mesh loses its lightmap UV stream: call
    /// [`Self::ensure_lightmap_uvs`] again if it is lightmapped.
    pub fn upload_mesh(
        &mut self,
        device: &wgpu::Device,
        mesh_id: u64,
        vertices: &[GpuSkinVertex],
        indices: &[u16],
    ) {
        let safe_verts: &[GpuSkinVertex] = if vertices.is_empty() {
            &[GpuSkinVertex {
                pos: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0; 2],
                joints: [0; 4],
                weights: [u16::MAX, 0, 0, 0],
            }]
        } else {
            vertices
        };
        let safe_indices: &[u16] = if indices.is_empty() {
            &[0, 0, 0]
        } else {
            indices
        };

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-vb"),
            contents: bytemuck::cast_slice(safe_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-ib"),
            contents: bytemuck::cast_slice(safe_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        self.meshes.insert(
            mesh_id,
            CachedSkinnedMesh {
                vertex_buf,
                vertex_capacity: safe_verts.len(),
                index_buf,
                index_count: indices.len() as u32,
                lightmap_uv_buf: None,
            },
        );
    }

    /// Convenience wrapper uploading a [`MeshData`] alongside parallel `joints` and `weights`
    /// slices under `mesh_id`.
    pub fn upload_mesh_data(
        &mut self,
        device: &wgpu::Device,
        mesh_id: u64,
        mesh: &MeshData,
        joints: &[[u16; 4]],
        weights: &[[f32; 4]],
    ) {
        let gpu_verts = GpuSkinVertex::from_mesh_data(mesh, joints, weights);
        self.upload_mesh(device, mesh_id, &gpu_verts, &mesh.indices);
    }

    /// Updates the vertex buffer of an already-uploaded `mesh_id` in place (e.g. after CPU morph
    /// target evaluation prior to GPU skeletal skinning).
    ///
    /// Returns `false` if `mesh_id` has not been uploaded via [`Self::upload_mesh`].
    pub fn update_mesh_vertices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_id: u64,
        vertices: &[GpuSkinVertex],
    ) -> bool {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.update_mesh_vertices_with(device, &mut uploader, mesh_id, vertices)
    }

    /// Like [`Self::update_mesh_vertices`], writing vertex updates through `uploader`.
    pub(crate) fn update_mesh_vertices_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        mesh_id: u64,
        vertices: &[GpuSkinVertex],
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_id) else {
            return false;
        };
        if vertices.is_empty() {
            return true;
        }
        if vertices.len() <= entry.vertex_capacity {
            uploader.write_buffer(&entry.vertex_buf, 0, bytemuck::cast_slice(vertices));
        } else {
            entry.vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-skinned-vb"),
                contents: bytemuck::cast_slice(vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            entry.vertex_capacity = vertices.len();
        }
        true
    }

    /// Evicts `mesh_id` from the GPU mesh cache, returning `true` if present.
    pub fn remove_mesh(&mut self, mesh_id: u64) -> bool {
        self.meshes.remove(&mesh_id).is_some()
    }

    /// Clears all cached GPU meshes and prepared draw records.
    pub fn clear_meshes(&mut self) {
        self.meshes.clear();
        self.prepared.clear();
    }

    fn flush_fallback_init(&self, queue: &wgpu::Queue) {
        self.shared.flush_fallback_init(queue);
    }

    fn ensure_pool_slot(&mut self, device: &wgpu::Device, slot_index: usize) {
        while self.draw_pool.len() <= slot_index {
            let idx = self.draw_pool.len();
            let ub_label = format!("relic-skinned-draw-ub-{idx}");
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&ub_label),
                contents: bytemuck::bytes_of(&SkinnedDrawUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg_label = format!("relic-skinned-draw-bg-{idx}");
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&bg_label),
                layout: &self.skin_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.draw_pool.push(PooledSkinSlot { buffer, bind_group });
        }
    }

    fn upload_draw_list(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        self.prepared.clear();
        for (slot_idx, call) in calls.iter().enumerate() {
            self.ensure_pool_slot(device, slot_idx);
            uploader.write_buffer(
                &self.draw_pool[slot_idx].buffer,
                0,
                bytemuck::bytes_of(&call.uniforms),
            );
            self.prepared.push(PreparedSkinDraw {
                mesh_id: call.mesh_id,
                key: call.key,
                pool_slot: slot_idx,
                material_bg: call.material_bg.cloned(),
                cast_shadow: call.cast_shadow,
            });
        }
    }

    /// Uploads camera, legacy single-sun [`Lighting`], and pooled per-draw joint palettes for `calls`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: &Lighting,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        let _ = self.default_scene_bg();
        self.flush_fallback_init(queue);
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_draw_list(device, &mut uploader, calls);
    }

    /// Uploads camera, multi-light [`SceneLighting`] (`MAX_LIGHTS = 128`), bound shadow-atlas view
    /// & comparison sampler, and pooled per-draw joint palettes for `calls`.
    pub fn prepare_lit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        self.prepare_lit_ibl(
            device,
            queue,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            None,
            None,
            calls,
        );
    }

    /// Binds the cluster masks and probe light read by the next lit upload.
    pub(crate) fn set_frame_bindings(&mut self, frame: &LitFrameBindings) {
        if self.frame != *frame {
            self.frame = frame.clone();
        }
    }

    /// Uploads camera, multi-light [`SceneLighting`], shadow-atlas view & sampler, optional
    /// split-sum [`IblEnvironment`], optional [`crate::TransmissionGrabChain`] view, and pooled
    /// per-draw joint palettes for `calls`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub fn prepare_lit_ibl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.prepare_lit_ibl_with(
            device,
            &mut uploader,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            calls,
        );
    }

    /// Like [`Self::prepare_lit_ibl`], writing uniforms and joint palettes through `uploader`.
    #[expect(
        clippy::too_many_arguments,
        reason = "low-level skinned preparation binds camera, lighting, shadow atlas, IBL environment, and transmission grab explicitly"
    )]
    pub(crate) fn prepare_lit_ibl_with(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        camera: &Camera,
        scene_lighting: &SceneLighting,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        ibl: Option<&IblEnvironment>,
        grab_view: Option<&wgpu::TextureView>,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        let _ = self.shared.update_lit_scene_bg(
            device,
            uploader,
            &self.uniform_buf,
            &mut self.cached_lit_scene_bg,
            camera,
            scene_lighting,
            shadow_view,
            shadow_sampler,
            ibl,
            grab_view,
            &self.frame,
        );
        self.use_lit_scene_bg = true;

        self.upload_draw_list(device, uploader, calls);
    }

    /// Uploads `light_view_proj` for shadow-atlas `slot` (`0..MAX_SHADOW_MAPS`) prior to calling
    /// [`Self::draw_shadow`]. Out-of-range slot indices are ignored safely.
    pub fn upload_shadow_slot(&self, queue: &wgpu::Queue, slot: usize, light_view_proj: Mat4) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload_shadow_slot_with(&mut uploader, slot, light_view_proj);
    }

    /// Like [`Self::upload_shadow_slot`], writing through `uploader`.
    pub(crate) fn upload_shadow_slot_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        light_view_proj: Mat4,
    ) {
        let Some(buf) = self.shadow_slot_buffers.get(slot) else {
            return;
        };
        let u = SkinnedShadowLightUniforms {
            view_proj: light_view_proj.to_cols_array_2d(),
        };
        uploader.write_buffer(buf, 0, bytemuck::bytes_of(&u));
    }

    /// Uploads a dual-hemisphere octahedral point-light shadow slot into `slot`.
    pub(crate) fn upload_octa_shadow_slot_with(
        &self,
        uploader: &mut crate::upload::BufferUploader<'_>,
        slot: usize,
        position: Vec3,
        far: f32,
    ) {
        let Some(bufs) = self.octa_shadow_slot_buffers.get(slot) else {
            return;
        };
        for (hemi, buf) in bufs.iter().enumerate() {
            let u = OctaShadowSlotUniforms::new(position, far, hemi);
            uploader.write_buffer(buf, 0, bytemuck::bytes_of(&u));
        }
    }

    /// Records all prepared skinned draws (`0..self.prepared_count()`) into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.prepared.len());
    }

    /// Records a single prepared skinned draw at `index` into `pass` (useful for back-to-front
    /// sorted transparent draws).
    pub fn draw_one(&self, pass: &mut wgpu::RenderPass<'_>, index: usize) {
        self.draw_range(pass, index..index.saturating_add(1));
    }

    /// Records a range of prepared skinned draws into `pass`.
    pub fn draw_range(&self, pass: &mut wgpu::RenderPass<'_>, range: Range<usize>) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        let scene_bg = if self.use_lit_scene_bg {
            self.cached_lit_scene_bg
                .as_ref()
                .map_or_else(|| self.default_scene_bg(), |(_, bg)| bg)
        } else {
            self.default_scene_bg()
        };

        for item in &self.prepared[start..end] {
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            let mat_bg = item
                .material_bg
                .as_ref()
                .unwrap_or_else(|| self.shared.defaults.bind_group());

            pass.set_pipeline(self.pipeline(item.key));
            pass.set_bind_group(0, scene_bg, &[]);
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, &self.draw_pool[item.pool_slot].bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            let lightmap_uvs = mesh.lightmap_uv_buf.as_ref();
            let lightmap_uvs = lightmap_uvs.unwrap_or_else(|| self.shared.no_lightmap_uvs());
            pass.set_vertex_buffer(1, lightmap_uvs.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    /// Records all shadow-casting (`cast_shadow == true`) prepared skinned draws into an active
    /// [`crate::ShadowAtlas`] depth render pass for `slot` (`0..MAX_SHADOW_MAPS`).
    ///
    /// Call [`crate::ShadowAtlas::set_tile_viewport`] before calling this method; this method
    /// binds its own skinned depth shadow pipeline automatically.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize) {
        self.draw_shadow_range(pass, slot, 0..self.prepared.len());
    }

    /// Records a single shadow-casting prepared skinned draw at `index` into `pass` for `slot`.
    pub fn draw_shadow_one(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize, index: usize) {
        self.draw_shadow_range(pass, slot, index..index.saturating_add(1));
    }

    /// Records shadow-casting prepared skinned draws within `range` into `pass` for `slot`.
    pub fn draw_shadow_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        range: Range<usize>,
    ) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        let light_bg = &self.shadow_slot_bgs[slot.min(MAX_SHADOW_MAPS - 1)];
        let mut bound_pipeline = false;

        for item in &self.prepared[start..end] {
            if !item.cast_shadow {
                continue;
            }
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            if !bound_pipeline {
                pass.set_pipeline(self.shadow_pipeline());
                pass.set_bind_group(0, light_bg, &[]);
                bound_pipeline = true;
            }
            pass.set_bind_group(1, &self.draw_pool[item.pool_slot].bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    /// Records shadow-casting prepared skinned draws within `range` into an active octahedral
    /// point-light shadow hemisphere pass for `(slot, hemisphere)`.
    pub(crate) fn draw_octa_shadow_range(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        hemisphere: usize,
        range: Range<usize>,
    ) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        if start >= end {
            return;
        }
        let light_bg = &self.octa_shadow_slot_bgs[slot.min(MAX_SHADOW_MAPS - 1)][hemisphere.min(1)];
        let mut bound_pipeline = false;

        for item in &self.prepared[start..end] {
            if !item.cast_shadow {
                continue;
            }
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            if !bound_pipeline {
                pass.set_pipeline(self.octa_shadow_pipeline());
                pass.set_bind_group(0, light_bg, &[]);
                bound_pipeline = true;
            }
            pass.set_bind_group(1, &self.draw_pool[item.pool_slot].bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
    /// Shared `@group(2)` [`SkinnedDrawUniforms`] bind-group layout (used by
    /// [`crate::OutlineMaskPipeline`] to stamp skinned meshes with zero extra uniform uploads).
    #[inline]
    pub fn skin_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.skin_bgl
    }

    /// Stamps prepared skinned draws within `range` into an active selection outline mask pass
    /// using `outline_pipeline`.
    pub fn draw_outline_mask_range(
        &self,
        outline_pipeline: &crate::OutlineMaskPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        range: Range<usize>,
    ) {
        let start = range.start.min(self.prepared.len());
        let end = range.end.min(self.prepared.len());
        for item in &self.prepared[start..end] {
            let Some(mesh) = self.meshes.get(&item.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            outline_pipeline.draw_skinned_buffers(
                pass,
                &self.draw_pool[item.pool_slot].bind_group,
                &mesh.vertex_buf,
                &mesh.index_buf,
                mesh.index_count,
            );
        }
    }

    /// Stamps a single prepared skinned draw at `index` into an active selection outline mask pass.
    pub fn draw_outline_mask_one(
        &self,
        outline_pipeline: &crate::OutlineMaskPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        index: usize,
    ) {
        self.draw_outline_mask_range(outline_pipeline, pass, index..index.saturating_add(1));
    }
}
#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use glam::{Quat, Vec3};
    use relic_core::{PerspectiveCamera, Vertex};

    use super::*;
    use crate::{
        DEFAULT_SHADOW_BIAS, GpuContext, GpuLight, GpuShadowSlot, InstanceData, InstancedMeshPass,
        OffscreenTarget, ShadowAtlas, ShadowPass, directional_shadow_matrix,
    };

    #[test]
    fn skin_vertex_and_draw_uniforms_are_16_byte_aligned_and_quantize_weights_cleanly() {
        assert_eq!(MAX_GPU_JOINTS, 64);
        assert_eq!(std::mem::size_of::<GpuSkinVertex>(), 48);
        assert_eq!(std::mem::size_of::<GpuSkinVertex>() % 16, 0);
        assert_eq!(std::mem::size_of::<SkinnedDrawUniforms>(), 4256);
        assert_eq!(std::mem::size_of::<SkinnedDrawUniforms>() % 16, 0);
        assert!(std::mem::size_of::<SkinnedDrawUniforms>() <= 16_384);
        assert_eq!(std::mem::size_of::<SkinnedShadowLightUniforms>(), 64);
        assert_eq!(std::mem::size_of::<SkinnedShadowLightUniforms>() % 16, 0);

        let v = GpuSkinVertex::new(
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.75],
            [0, 1, 2, 3],
            [0.5, 0.5, 0.0, 0.0],
        );
        let sum_u32: u32 = v.weights.iter().copied().map(u32::from).sum();
        assert_eq!(
            sum_u32, 65535,
            "quantized Unorm16x4 weights must sum to exact 1.0 (65535)"
        );
        let unpacked = v.normalized_weights();
        assert!((unpacked[0] - 0.5).abs() < 1e-4 && (unpacked[1] - 0.5).abs() < 1e-4);

        let zero_fallback =
            GpuSkinVertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2], [2, 0, 0, 0], [0.0; 4]);
        assert_eq!(zero_fallback.weights, [65535, 0, 0, 0]);
    }

    #[test]
    fn a_translucent_material_packs_its_shares_into_the_skinned_volume_slot() {
        let joints = [Mat4::IDENTITY];
        let opaque =
            SkinnedDrawUniforms::from_standard_material(&joints, &StandardMaterial::default());
        assert!(opaque.extra_params[2] >= 0.0);
        assert_eq!(&opaque.volume_iridescence[..3], &[0.0; 3]);

        let leaf = StandardMaterial::default()
            .with_translucency_linear(0.5, [1.0, 0.8, 0.2])
            .with_iridescence(0.75, 1.3);
        let packed = SkinnedDrawUniforms::from_standard_material(&joints, &leaf);
        assert_eq!(packed.extra_params[2], TRANSLUCENT_THICKNESS);
        assert_eq!(packed.volume_iridescence, [0.5, 0.4, 0.1, 0.75]);

        // Refraction wins: glass keeps its thickness and absorption.
        let glass = StandardMaterial::tinted_glass(0x2fd0a0, 0.5);
        let refractive = SkinnedDrawUniforms::from_standard_material(
            &joints,
            &glass.with_translucency(0.5, 0xffffff),
        );
        assert_eq!(refractive.extra_params[2], 0.5);
        assert_eq!(
            refractive.volume_iridescence,
            SkinnedDrawUniforms::from_standard_material(&joints, &glass).volume_iridescence
        );
    }

    #[test]
    fn the_later_of_translucency_and_a_volume_builder_wins_on_a_skinned_mesh() {
        let plain = SkinnedDrawUniforms::new(&[Mat4::IDENTITY], [1.0; 3]);
        let glass = plain.with_transmission(1.0, 1.5, 0.5);
        let leaf = glass.with_translucency([0.5, 0.4, 0.1]);
        // Translucency last: transmission off, the slot holds its shares.
        assert_eq!(leaf.physical_params[2], 0.0);
        assert_eq!(leaf.extra_params[2], TRANSLUCENT_THICKNESS);
        assert_eq!(&leaf.volume_iridescence[..3], &[0.5, 0.4, 0.1]);
        // A volume builder last: translucency ends and the volume starts clear.
        let thick = leaf.with_thickness(0.25);
        assert_eq!(thick.extra_params[2], 0.25);
        assert_eq!(&thick.volume_iridescence[..3], &[0.0; 3]);
        let clear = leaf.with_transmission(1.0, 1.5, 0.5);
        assert_eq!(clear.physical_params[2], 1.0);
        assert_eq!(clear.extra_params[2], 0.5);
        assert_eq!(&clear.volume_iridescence[..3], &[0.0; 3]);
        let tinted = leaf.with_volume_absorption([0.0, 2.0, 0.0]);
        assert_eq!(tinted.extra_params[2], 0.0);
        assert_eq!(&tinted.volume_iridescence[..3], &[0.0, 2.0, 0.0]);
        // A refractive volume is left alone by the volume builders.
        assert_eq!(glass.with_volume_absorption([0.0; 3]).extra_params[2], 0.5);
    }

    /// Builds a segmented vertical square bar spanning `x, z in [-half_w, +half_w]`, `y in [0.0, height]`
    /// bound to 2 bones: joint `0` at `(0, 0, 0)` and joint `1` hinged at `(0, 1.0, 0)`.
    fn build_two_bone_segmented_bar(
        half_w: f32,
        height: f32,
        rings: u32,
    ) -> (Vec<GpuSkinVertex>, Vec<u16>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let weight_for_y = |y: f32| -> ([u16; 4], [f32; 4]) {
            let w1 = ((y - 0.85) / 0.30).clamp(0.0, 1.0);
            ([0, 1, 0, 0], [1.0 - w1, w1, 0.0, 0.0])
        };

        // Four outward CCW side faces (+Z, +X, -Z, -X) subdivided into `rings` vertical segments.
        let faces: [([f32; 3], [[f32; 2]; 2]); 4] = [
            ([0.0, 0.0, 1.0], [[-half_w, half_w], [half_w, half_w]]),
            ([1.0, 0.0, 0.0], [[half_w, half_w], [half_w, -half_w]]),
            ([0.0, 0.0, -1.0], [[half_w, -half_w], [-half_w, -half_w]]),
            ([-1.0, 0.0, 0.0], [[-half_w, -half_w], [-half_w, half_w]]),
        ];

        for (normal, [c0, c1]) in faces {
            let base = vertices.len() as u16;
            for r in 0..=rings {
                let v_frac = r as f32 / rings as f32;
                let y = height * v_frac;
                let (joints, weights) = weight_for_y(y);
                vertices.push(GpuSkinVertex::new(
                    [c0[0], y, c0[1]],
                    normal,
                    [0.0, v_frac],
                    joints,
                    weights,
                ));
                vertices.push(GpuSkinVertex::new(
                    [c1[0], y, c1[1]],
                    normal,
                    [1.0, v_frac],
                    joints,
                    weights,
                ));
            }
            for r in 0..rings as u16 {
                let row0 = base + r * 2;
                let row1 = row0 + 2;
                // CCW outward: (row0, row0+1, row1+1) and (row0, row1+1, row1)
                indices.extend_from_slice(&[row0, row0 + 1, row1 + 1, row0, row1 + 1, row1]);
            }
        }

        // Top cap at `y = height` (+Y normal, 100% joint 1).
        let top_base = vertices.len() as u16;
        let (tj, tw) = weight_for_y(height);
        for ([x, z], uv) in [
            ([-half_w, half_w], [0.0, 1.0]),
            ([half_w, half_w], [1.0, 1.0]),
            ([half_w, -half_w], [1.0, 0.0]),
            ([-half_w, -half_w], [0.0, 0.0]),
        ] {
            vertices.push(GpuSkinVertex::new(
                [x, height, z],
                [0.0, 1.0, 0.0],
                uv,
                tj,
                tw,
            ));
        }
        indices.extend_from_slice(&[
            top_base,
            top_base + 1,
            top_base + 2,
            top_base,
            top_base + 2,
            top_base + 3,
        ]);

        let _ = Vertex {
            pos: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
        };
        (vertices, indices)
    }

    #[test]
    fn skinned_mesh_pass_bends_2_bone_bar_and_casts_bent_animated_pcf_shadow_onto_floor() {
        let Ok(gpu) = GpuContext::headless() else {
            return;
        };
        let formats = TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        };
        let (w, h) = (160_u32, 128_u32);
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);
        let atlas = ShadowAtlas::with_size(&gpu.device, 1024);
        let shadow_pass = ShadowPass::new(&gpu.device);

        // Camera views the 2-bone bar (`y in 0..2`) and the floor (`y = 0`):
        // - Unbent top tip `(0.0, 1.78, 0.0)` projects into the upper sky above the floor horizon.
        // - Bent `+X` arm `(0.78, 1.0, 0.0)` projects clearly to the right of the vertical trunk.
        // - Floor point `(0.78, 0.0, -0.22)` sits directly under the bent `+X` arm's directional shadow!
        let cam = PerspectiveCamera::new(0.82, w as f32 / h as f32, 0.1, 40.0)
            .look_at(Vec3::new(0.25, 1.18, 3.55), Vec3::new(0.32, 0.85, 0.0));

        let mut floor_pass = InstancedMeshPass::planes(&gpu.device, formats, 2);
        let floor_inst = [InstanceData::new(
            Vec3::ZERO,
            Vec3::new(5.0, 1.0, 2.4),
            Quat::IDENTITY,
            [0.88, 0.88, 0.88],
        )
        .with_metallic(0.0)
        .with_roughness(0.75)
        .unfogged()];

        let mut skinned_pass = SkinnedMeshPass::new(&gpu.device, formats);
        let (bar_verts, bar_indices) = build_two_bone_segmented_bar(0.17, 2.0, 16);
        skinned_pass.upload_mesh(&gpu.device, 1, &bar_verts, &bar_indices);
        assert!(skinned_pass.has_mesh(1));
        assert_eq!(skinned_pass.cached_mesh_count(), 1);

        // Overhead directional light tilted slightly from +Z (`(0, 1, 0.22)`) so an arm overhanging
        // `(x = 0.78, y = 1.0, z = 0.0)` casts its shadow onto `(x = 0.78, y = 0.0, z = -0.22)`.
        let sun_dir = Vec3::new(0.0, 1.0, 0.22);
        let sun_vp = directional_shadow_matrix(sun_dir, Vec3::new(0.3, 0.7, 0.0), 3.2);
        shadow_pass.upload_slot(&gpu.queue, 0, sun_vp);
        skinned_pass.upload_shadow_slot(&gpu.queue, 0, sun_vp);

        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, sun_vp, DEFAULT_SHADOW_BIAS);
        let lighting = SceneLighting {
            ambient_intensity: 0.08,
            environment_intensity: 0.0,
            rim_intensity: 0.0,
            lights: vec![GpuLight::directional(sun_dir, [1.0, 1.0, 1.0], 1.6).with_shadow_slot(0)],
            shadows,
            shadow_count: 1,
            shadow_atlas_size: atlas.size() as f32,
            ..SceneLighting::default()
        };

        // Joint 0 bind is identity at `(0, 0, 0)`; Joint 1 bind pivot is `(0, 1.0, 0)`.
        let ibm_0 = Mat4::IDENTITY;
        let ibm_1 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));

        let unbent_joints = [
            Mat4::IDENTITY * ibm_0,
            Mat4::from_translation(Vec3::Y) * ibm_1,
        ];
        // Rotate Joint 1 by -90° around Z at pivot `(0, 1.0, 0)`, bending `y in 1..2` horizontally along +X!
        let bent_world_1 =
            Mat4::from_rotation_translation(Quat::from_rotation_z(-FRAC_PI_2), Vec3::Y);
        let bent_joints = [Mat4::IDENTITY * ibm_0, bent_world_1 * ibm_1];

        let render_pose =
            |sp: &mut SkinnedMeshPass, fp: &mut InstancedMeshPass, joints: &[Mat4; 2]| -> Vec<u8> {
                fp.upload_lit(
                    &gpu.device,
                    &gpu.queue,
                    &cam,
                    &lighting,
                    atlas.view(),
                    atlas.sampler(),
                    &floor_inst,
                );
                let skin_u = SkinnedDrawUniforms::new(joints, [0.95, 0.35, 0.12])
                    .with_metallic(0.1)
                    .with_roughness(0.45)
                    .unfogged();
                let calls = [SkinnedDrawCall::new(1, skin_u)];
                sp.prepare_lit(
                    &gpu.device,
                    &gpu.queue,
                    &cam,
                    &lighting,
                    atlas.view(),
                    atlas.sampler(),
                    &calls,
                );

                let mut enc = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut spass = atlas.begin_pass(&mut enc);
                    atlas.set_tile_viewport(&mut spass, 0, 1);
                    shadow_pass.bind_pipeline(&mut spass);
                    fp.draw_shadow(&mut spass, shadow_pass.slot_bind_group(0), 0..1);
                    sp.draw_shadow(&mut spass, 0);
                }
                {
                    let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
                    fp.draw(&mut cpass);
                    sp.draw(&mut cpass);
                }
                gpu.queue.submit([enc.finish()]);
                target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
            };

        let unbent_rgba = render_pose(&mut skinned_pass, &mut floor_pass, &unbent_joints);
        let bent_rgba = render_pose(&mut skinned_pass, &mut floor_pass, &bent_joints);

        let sample_world = |rgba: &[u8], world: Vec3| -> [u8; 3] {
            let [sx, sy] = cam
                .project_to_screen(world, w as f32, h as f32)
                .expect("point must project inside viewport");
            let x = (sx.floor() as i32).clamp(0, w as i32 - 1) as u32;
            let y = (sy.floor() as i32).clamp(0, h as i32 - 1) as u32;
            let idx = ((y * w + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
        };

        // 1) Unbent top `(0.0, 1.75, 0.17)` has orange bar pixels when unbent, and pure black sky `(0,0,0)` when bent!
        let top_unbent = sample_world(&unbent_rgba, Vec3::new(0.0, 1.75, 0.17));
        let top_bent = sample_world(&bent_rgba, Vec3::new(0.0, 1.75, 0.17));
        assert!(
            top_unbent[0] > 100 && top_unbent[0] > top_unbent[2] + 50,
            "unbent bar top must appear at (0, 1.75), got {top_unbent:?}"
        );
        assert_eq!(
            top_bent,
            [0, 0, 0],
            "after 90-deg +X bend, unbent top (0, 1.75) must be empty background, got {top_bent:?}"
        );

        // 2) Bent `+X` region `(0.78, 1.0, 0.17)` (`x > 0.6`!) is empty before bending and brightly rendered after bending!
        let arm_unbent = sample_world(&unbent_rgba, Vec3::new(0.78, 1.0, 0.17));
        let arm_bent = sample_world(&bent_rgba, Vec3::new(0.78, 1.0, 0.17));
        assert_eq!(
            arm_unbent,
            [0, 0, 0],
            "before bending, +X region (0.78, 1.0) must be empty background, got {arm_unbent:?}"
        );
        assert!(
            arm_bent[0] > 100 && arm_bent[0] > arm_bent[2] + 50,
            "bent +X arm (x = 0.78 > 0.6) must render orange bar pixels, got {arm_bent:?}"
        );

        // 3) Cast PCF shadow on the floor at `(0.78, 0.0, -0.22)` bends along `+X` too:
        //    brightly lit when the bar is vertical, and darkened by the overhanging `+X` arm when bent!
        let floor_shadow_unbent = sample_world(&unbent_rgba, Vec3::new(0.78, 0.0, -0.22));
        let floor_shadow_bent = sample_world(&bent_rgba, Vec3::new(0.78, 0.0, -0.22));
        let floor_open_bent = sample_world(&bent_rgba, Vec3::new(0.78, 0.0, 0.55));
        assert!(
            floor_shadow_unbent[0] > floor_shadow_bent[0] + 65
                && floor_open_bent[0] > floor_shadow_bent[0] + 65,
            "cast floor shadow must bend along +X under the bent arm (unbent_floor={floor_shadow_unbent:?}, bent_shadow={floor_shadow_bent:?}, open_floor={floor_open_bent:?})"
        );

        // 4) Dynamic vertex update (`update_mesh_vertices`) + multi-draw pooling:
        //    shift base vertices by +0.15 along Y (simulating a morph target) and draw two characters
        //    in the same frame with distinct pooled joint palettes!
        let morphed_verts: Vec<GpuSkinVertex> = bar_verts
            .iter()
            .map(|v| {
                let mut mv = *v;
                mv.pos[1] += 0.15;
                mv
            })
            .collect();
        assert!(skinned_pass.update_mesh_vertices(&gpu.device, &gpu.queue, 1, &morphed_verts));
        let left_char = SkinnedDrawUniforms::new(
            &[
                Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.0)),
                Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.0)),
            ],
            [0.1, 0.9, 0.2],
        )
        .emissive()
        .unfogged();
        let right_char = SkinnedDrawUniforms::new(&bent_joints, [0.1, 0.3, 1.0])
            .emissive()
            .unfogged();
        skinned_pass.prepare(
            &gpu.device,
            &gpu.queue,
            &cam,
            &Lighting::default(),
            &[
                SkinnedDrawCall::new(1, left_char),
                SkinnedDrawCall::new(1, right_char),
            ],
        );
        assert_eq!(skinned_pass.prepared_count(), 2);
        assert!(skinned_pass.pool_capacity() >= 2);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut cpass = target.begin(&mut enc, wgpu::Color::BLACK);
            skinned_pass.draw(&mut cpass);
        }
        gpu.queue.submit([enc.finish()]);
        let two_chars = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        let left_px = sample_world(&two_chars, Vec3::new(-0.9, 1.2, 0.17));
        let right_px = sample_world(&two_chars, Vec3::new(0.95, 1.0, 0.17));
        assert!(
            left_px[1] > 220 && left_px[1] > left_px[2] + 90 && left_px[1] > left_px[0] + 120,
            "first pooled skinned draw must keep its green color & left pose, got {left_px:?}"
        );
        assert!(
            right_px[2] > 220 && right_px[2] > right_px[1] + 80 && right_px[2] > right_px[0] + 120,
            "second pooled skinned draw must keep its blue color & morphed +X bent pose, got {right_px:?}"
        );
    }
}
