//! 4-bone linear-blend GPU skeletal skinning pass ([`SkinnedMeshPass`]) with full multi-light
//! Cook-Torrance GGX PBR shading (`MAX_LIGHTS = 128`), 9-tap PCF shadow receiving, 4-slot material
//! textures, dynamic morph-target vertex updates, and a depth-only skinned shadow-caster pipeline.
//!
//! Requires only [`wgpu::Features::empty()`] and [`wgpu::Limits::downlevel_defaults()`]:
//! scene lighting (`~8.6 KiB` at `@group(0)`) and per-character 64-bone joint palettes (`4,160 B`
//! pooled at `@group(2)`) stay strictly within the `16 KiB` portable uniform-buffer limit with zero
//! storage buffers.

use std::collections::HashMap;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{Camera, Material, MeshData, StandardMaterial};
use wgpu::util::DeviceExt;

use crate::context::{DEPTH_FORMAT, TargetFormats, color_target, uniform_entry};
use crate::ibl::{DummyIbl, IblEnvironment, sampled_cube_entry};
use crate::mesh::{Lighting, MeshPipelineKey, MeshUniforms, SceneLighting};
use crate::shadow::{
    MAX_SHADOW_MAPS, create_depth_texture, create_shadow_comparison_sampler,
    record_depth_clear_pass,
};
use crate::texture::{DefaultTextures, sampled_texture_entry};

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
/// surface parameters (4,208 bytes, 16-byte aligned, well below WebGPU's `16,384`-byte limit).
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
    /// `[ao_intensity, alpha_cutoff, thickness, 0.0]` (default `[1.0, 0.0, 0.5, 0.0]`).
    pub extra_params: [f32; 4],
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
            .with_alpha_cutoff(material.alpha_cutoff)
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
    /// `ior` in `1.0..=2.5`, and world refraction `thickness >= 0.0`).
    #[inline]
    #[must_use]
    pub fn with_transmission(mut self, transmission: f32, ior: f32, thickness: f32) -> Self {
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

const SKINNED_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_shadow: vec4<f32>,
};

struct ShadowSlot {
    light_view_proj: mat4x4<f32>,
    atlas_rect_bias: vec4<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    fog_color: vec4<f32>,
    env_params: vec4<f32>,
    ambient: vec4<f32>,
    counts: vec4<f32>,
    ibl_params: vec4<f32>,
    csm_splits: vec4<f32>,
    camera_forward: vec4<f32>,
    lights: array<GpuLight, 128>,
    shadows: array<ShadowSlot, 16>,
};

struct SkinnedDrawUniforms {
    joints: array<mat4x4<f32>, 64>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    emissive_fog_shadow: vec4<f32>,
    uv_transform: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    extra_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var shadow_atlas: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var ibl_sampler: sampler;
@group(0) @binding(4) var ibl_irradiance: texture_cube<f32>;
@group(0) @binding(5) var ibl_prefiltered: texture_cube<f32>;
@group(0) @binding(6) var ibl_brdf_lut: texture_2d<f32>;
@group(0) @binding(7) var transmission_grab: texture_2d<f32>;

@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;

@group(2) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color_metallic: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) emissive_fog_shadow: vec3<f32>,
    @location(5) mat_params: vec4<f32>,
};

fn rotate_env_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

@vertex
fn vs_main(v: VertIn) -> VertOut {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];

    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;

    let c0 = skin_mat[0].xyz;
    let c1 = skin_mat[1].xyz;
    let c2 = skin_mat[2].xyz;
    let det_sign = select(-1.0, 1.0, dot(c0, cross(c1, c2)) >= 0.0);
    let cof_n = (cross(c1, c2) * v.normal.x + cross(c2, c0) * v.normal.y + cross(c0, c1) * v.normal.z) * det_sign;
    let fallback_n = (skin_mat * vec4<f32>(v.normal, 0.0)).xyz;
    let raw_n = select(fallback_n, cof_n, dot(cof_n, cof_n) > 1e-12);
    let world_normal = normalize(select(vec3<f32>(0.0, 1.0, 0.0), raw_n, dot(raw_n, raw_n) > 1e-12));

    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.color_metallic = skin.color_metallic;
    out.uv = v.uv * skin.uv_transform.xy + skin.uv_transform.zw;
    out.emissive_fog_shadow = skin.emissive_fog_shadow.xyz;
    out.mat_params = skin.material_params;
    return out;
}

fn d_ggx_a2(ndoth: f32, a2: f32) -> f32 {
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-12);
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow5(clamp(1.0 - cos_theta, 0.0, 1.0));
}

fn d_charlie_inv(ndoth: f32, inv_alpha: f32) -> f32 {
    let sin2h = max(1.0 - ndoth * ndoth, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / TAU;
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

fn studio_env(refl: vec3<f32>, key_dir: vec3<f32>, key_tint: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky_t = smoothstep(-0.2, 0.9, refl.y);
    let ground = vec3<f32>(0.025, 0.022, 0.02);
    let zenith = vec3<f32>(0.24, 0.27, 0.34);
    let horizon = vec3<f32>(0.42, 0.40, 0.38) * exp(-abs(refl.y) * 5.0);

    let soft_sharp = mix(28.0, 2.5, roughness);
    let softbox = pow(max(dot(refl, normalize(key_dir + vec3<f32>(0.0, 0.45, 0.0))), 0.0), soft_sharp)
        * (1.6 - 1.05 * roughness) * vec3<f32>(1.0, 0.96, 0.88) * key_tint;
    let cool_panel = pow(max(dot(refl, normalize(vec3<f32>(0.7, 0.35, -0.6))), 0.0), mix(18.0, 2.0, roughness))
        * (0.75 - 0.45 * roughness) * vec3<f32>(0.68, 0.82, 1.0);

    return mix(ground, zenith, sky_t) + horizon * (1.0 - 0.5 * roughness) + softbox + cool_panel;
}

struct BrdfSurface {
    n: vec3<f32>,
    v: vec3<f32>,
    albedo_diff: vec3<f32>,
    f0: vec3<f32>,
    ndotv: f32,
    alpha2: f32,
    k_direct: f32,
    gv: f32,
    has_clearcoat: bool,
    clearcoat: f32,
    cc_alpha2: f32,
    cc_k_direct: f32,
    gv_cc: f32,
    has_sheen: bool,
    sheen_scaled: vec3<f32>,
    sheen_inv_alpha: f32,
};

fn build_brdf_surface(
    n: vec3<f32>,
    v: vec3<f32>,
    ndotv: f32,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
    transmission: f32,
    clearcoat: f32,
    cc_rough: f32,
    sheen_rgb: vec3<f32>,
    sheen_rough: f32,
) -> BrdfSurface {
    let alpha = max(roughness * roughness, 0.002);
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let gv = ndotv / max(ndotv * (1.0 - k_direct) + k_direct, 1e-5);
    let has_clearcoat = clearcoat > 1e-4;
    var cc_alpha2 = 0.0;
    var cc_k_direct = 0.0;
    var gv_cc = 0.0;
    if has_clearcoat {
        let cc_alpha = max(cc_rough * cc_rough, 0.002);
        cc_alpha2 = cc_alpha * cc_alpha;
        let cc_r = cc_rough + 1.0;
        cc_k_direct = (cc_r * cc_r) * 0.125;
        gv_cc = ndotv / max(ndotv * (1.0 - cc_k_direct) + cc_k_direct, 1e-5);
    }
    let has_sheen = max(sheen_rgb.x, max(sheen_rgb.y, sheen_rgb.z)) > 1e-4;
    var sheen_inv_alpha = 0.0;
    if has_sheen {
        sheen_inv_alpha = 1.0 / max(sheen_rough * sheen_rough, 0.002);
    }
    var surf: BrdfSurface;
    surf.n = n;
    surf.v = v;
    surf.albedo_diff = albedo * ((1.0 - metallic) * (1.0 - transmission) * (1.0 / PI));
    surf.f0 = f0;
    surf.ndotv = ndotv;
    surf.alpha2 = alpha * alpha;
    surf.k_direct = k_direct;
    surf.gv = gv;
    surf.has_clearcoat = has_clearcoat;
    surf.clearcoat = clearcoat;
    surf.cc_alpha2 = cc_alpha2;
    surf.cc_k_direct = cc_k_direct;
    surf.gv_cc = gv_cc;
    surf.has_sheen = has_sheen;
    surf.sheen_scaled = (1.0 - metallic) * sheen_rgb;
    surf.sheen_inv_alpha = sheen_inv_alpha;
    return surf;
}

fn eval_direct_brdf(
    surf: BrdfSurface,
    l: vec3<f32>,
    ndotl: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(surf.v + l);
    let ndoth = max(dot(surf.n, h), 0.0);
    let vdoth = max(dot(surf.v, h), 0.0);

    let d = d_ggx_a2(ndoth, surf.alpha2);
    let gl = ndotl / max(ndotl * (1.0 - surf.k_direct) + surf.k_direct, 1e-5);
    let g = surf.gv * gl;
    let f = f_schlick(vdoth, surf.f0);

    let inv_denom = 1.0 / max(4.0 * surf.ndotv * ndotl, 1e-4);
    let spec = (d * g * inv_denom) * f;
    var base = (vec3<f32>(1.0) - f) * surf.albedo_diff + spec;

    if surf.has_sheen {
        base += surf.sheen_scaled * (d_charlie_inv(ndoth, surf.sheen_inv_alpha) * v_neubelt(surf.ndotv, ndotl));
    }

    if surf.has_clearcoat {
        let d_cc = d_ggx_a2(ndoth, surf.cc_alpha2);
        let gl_cc = ndotl / max(ndotl * (1.0 - surf.cc_k_direct) + surf.cc_k_direct, 1e-5);
        let f_cc = f_schlick(vdoth, vec3<f32>(0.04));
        let spec_cc = (surf.clearcoat * d_cc * (surf.gv_cc * gl_cc) * inv_denom) * f_cc;
        base = base * (vec3<f32>(1.0) - surf.clearcoat * f_cc) + spec_cc;
    }

    return base * (radiance * ndotl);
}

fn distance_attenuation_sq(dist2: f32, cutoff_range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist2, 0.04);
    if cutoff_range <= 0.0 {
        return inv_sq;
    }
    let r2 = dist2 / (cutoff_range * cutoff_range);
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * window * window;
}

fn get_shadow_slot(idx: u32) -> ShadowSlot {
    switch idx {
        case 0u: { return u.shadows[0]; }
        case 1u: { return u.shadows[1]; }
        case 2u: { return u.shadows[2]; }
        case 3u: { return u.shadows[3]; }
        case 4u: { return u.shadows[4]; }
        case 5u: { return u.shadows[5]; }
        case 6u: { return u.shadows[6]; }
        case 7u: { return u.shadows[7]; }
        case 8u: { return u.shadows[8]; }
        case 9u: { return u.shadows[9]; }
        case 10u: { return u.shadows[10]; }
        case 11u: { return u.shadows[11]; }
        case 12u: { return u.shadows[12]; }
        case 13u: { return u.shadows[13]; }
        case 14u: { return u.shadows[14]; }
        default: { return u.shadows[15]; }
    }
}

fn sample_shadow_slot_at(slot_idx: u32, offset_pos: vec3<f32>, ndotl: f32) -> f32 {
    let shadow_count = u32(u.counts.y);
    if slot_idx >= shadow_count {
        return 1.0;
    }
    let slot = get_shadow_slot(slot_idx);
    let tile_size = slot.atlas_rect_bias.z;
    if tile_size <= 0.0 {
        return 1.0;
    }
    let clip = slot.light_view_proj * vec4<f32>(offset_pos, 1.0);
    if clip.w <= 1e-6 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if local_uv.x < 0.0 || local_uv.x > 1.0 || local_uv.y < 0.0 || local_uv.y > 1.0
        || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    let tile_min = slot.atlas_rect_bias.xy;
    let base_uv = tile_min + local_uv * tile_size;
    let inv_atlas = 1.0 / max(u.counts.z, 1.0);
    let half_texel = 0.5 * inv_atlas;
    let uv_min = tile_min + vec2<f32>(half_texel);
    let uv_max = tile_min + vec2<f32>(tile_size - half_texel);
    let slope_bias = slot.atlas_rect_bias.w * (1.0 + 1.5 * (1.0 - ndotl));
    let ref_depth = clamp(ndc.z - slope_bias, 0.0, 1.0);

    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_offset = vec2<f32>(f32(dx), f32(dy)) * inv_atlas;
            let sample_uv = clamp(base_uv + tap_offset, uv_min, uv_max);
            sum += textureSampleCompareLevel(shadow_atlas, shadow_sampler, sample_uv, ref_depth);
        }
    }
    return sum * (1.0 / 9.0);
}

fn sample_shadow_pcf(
    slot_idx: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
) -> f32 {
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    return sample_shadow_slot_at(slot_idx, offset_pos, ndotl);
}

fn sample_csm_shadow_pcf(
    base_slot: u32,
    cascade_count: u32,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
) -> f32 {
    let shadow_count = u32(u.counts.y);
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
    for (var c: u32 = 0u; c < cascade_count; c = c + 1u) {
        let slot_idx = base_slot + c;
        if slot_idx >= shadow_count {
            break;
        }
        let slot = get_shadow_slot(slot_idx);
        if slot.atlas_rect_bias.z <= 0.0 {
            continue;
        }
        let offset_scale = 1.0 + 0.5 * f32(c);
        let offset_pos = world_pos + geom_n * (normal_offset * offset_scale * (1.0 - 0.5 * ndotl));
        let clip = slot.light_view_proj * vec4<f32>(offset_pos, 1.0);
        if clip.w > 1e-6 {
            let ndc = clip.xyz / clip.w;
            let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if local_uv.x >= 0.02 && local_uv.x <= 0.98
                && local_uv.y >= 0.02 && local_uv.y <= 0.98
                && ndc.z >= 0.02 && ndc.z <= 0.98 {
                return sample_shadow_slot_at(slot_idx, offset_pos, ndotl);
            }
        }
    }
    return 1.0;
}

fn select_point_cube_face(rel: vec3<f32>) -> u32 {
    let a = abs(rel);
    if a.x >= a.y && a.x >= a.z {
        return select(1u, 0u, rel.x >= 0.0);
    }
    if a.y >= a.z {
        return select(3u, 2u, rel.y >= 0.0);
    }
    return select(5u, 4u, rel.z >= 0.0);
}

fn sample_point_shadow_pcf(
    base_slot: u32,
    light_pos: vec3<f32>,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    light_dir: vec3<f32>,
    normal_offset: f32,
) -> f32 {
    let ndotl = clamp(dot(geom_n, light_dir), 0.0, 1.0);
    let offset_pos = world_pos + geom_n * (normal_offset * (1.0 - 0.5 * ndotl));
    let face = select_point_cube_face(offset_pos - light_pos);
    return sample_shadow_slot_at(base_slot + face, offset_pos, ndotl);
}

fn perturb_normal(
    geom_n: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_rgb: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    if abs(normal_scale) <= 1e-4 {
        return geom_n;
    }
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) <= 1e-10 {
        return geom_n;
    }
    let sign_det = select(-1.0, 1.0, det >= 0.0);
    let pu = (dp1 * duv2.y - dp2 * duv1.y) * sign_det;
    let pv = (dp2 * duv1.x - dp1 * duv2.x) * sign_det;
    let t_ortho = pu - geom_n * dot(geom_n, pu);
    let b_ortho = pv - geom_n * dot(geom_n, pv);
    let t_len2 = dot(t_ortho, t_ortho);
    let b_len2 = dot(b_ortho, b_ortho);
    if t_len2 <= 1e-10 || b_len2 <= 1e-10 {
        return geom_n;
    }
    let t = t_ortho * inverseSqrt(t_len2);
    let b = b_ortho * inverseSqrt(b_len2);
    let ts_n = vec3<f32>(
        (map_rgb.x * 2.0 - 1.0) * normal_scale,
        (map_rgb.y * 2.0 - 1.0) * normal_scale,
        max(map_rgb.z * 2.0 - 1.0, 1e-3),
    );
    return normalize(t * ts_n.x + b * ts_n.y + geom_n * ts_n.z);
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // CRITICAL PORTABILITY: sample all 5 material textures and compute derivatives unconditionally
    // in uniform control flow at the top of `fs_main`.
    let albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
    let roughness_sample = textureSample(roughness_tex, mat_sampler, in.uv);
    let emissive_sample = textureSample(emissive_tex, mat_sampler, in.uv);
    let ao_sample = textureSample(ao_tex, mat_sampler, in.uv);
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);

    let albedo = in.color_metallic.rgb * albedo_sample.rgb;
    let alpha = clamp(in.mat_params.z * albedo_sample.a, 0.0, 1.0);
    let alpha_cutoff = skin.extra_params.y;
    if alpha_cutoff > 0.0 && alpha < alpha_cutoff {
        discard;
    }

    let glow = in.emissive_fog_shadow.x;
    var shaded = albedo;

    if glow >= 0.0 {
        let metallic = clamp(in.color_metallic.w, 0.0, 1.0);
        let roughness = clamp(in.mat_params.x * roughness_sample.g, 0.04, 1.0);
        let rim_strength = max(in.mat_params.y, 0.0);
        let normal_scale = in.mat_params.w;
        let receive_shadow = in.emissive_fog_shadow.z >= 0.5;
        let ao_intensity = clamp(skin.extra_params.x, 0.0, 1.0);
        let ao = clamp(mix(1.0, ao_sample.r, ao_intensity), 0.0, 1.0);

        let clearcoat = clamp(skin.physical_params.x, 0.0, 1.0);
        let cc_rough = clamp(skin.physical_params.y, 0.04, 1.0);
        let transmission = clamp(skin.physical_params.z, 0.0, 1.0);
        let ior = clamp(skin.physical_params.w, 1.0, 2.5);
        let thickness = max(skin.extra_params.z, 0.0);
        let sheen_rgb = max(skin.sheen_params.rgb, vec3<f32>(0.0));
        let sheen_rough = clamp(skin.sheen_params.w, 0.04, 1.0);

        let face_sign = select(-1.0, 1.0, front_facing);
        let geom_n = normalize(in.world_normal) * face_sign;
        let n = perturb_normal(geom_n, dp1, dp2, duv1, duv2, normal_sample.rgb, normal_scale);
        let v = normalize(u.camera_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, v), 1e-4);

        let ior_ratio = (ior - 1.0) / (ior + 1.0);
        let dielec_f0 = clamp(ior_ratio * ior_ratio, 0.0, 0.25);
        let f0 = mix(vec3<f32>(dielec_f0), albedo, metallic);

        let surf = build_brdf_surface(
            n, v, ndotv, albedo, f0, metallic, roughness,
            transmission, clearcoat, cc_rough, sheen_rgb, sheen_rough,
        );

        let env_scale = max(u.env_params.x, 0.0);
        let rim_global = max(u.env_params.y, 0.0);
        let bevel_strength = u.env_params.z;

        var lo = vec3<f32>(0.0);
        var hemi_extra = vec3<f32>(0.0);
        var primary_key_dir = normalize(vec3<f32>(-0.45, 0.78, 0.72));
        var primary_key_tint = vec3<f32>(1.0);
        var found_dir = false;

        let light_count = min(u32(u.counts.x), 128u);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            let pos_kind = u.lights[i].pos_kind;
            let kind = pos_kind.w;

            if kind < 0.5 {
                let dir_range = u.lights[i].dir_range;
                let color_int = u.lights[i].color_intensity;
                let l_color = color_int.rgb;
                let l_intensity = color_int.w;
                let l = normalize(dir_range.xyz);
                if !found_dir {
                    primary_key_dir = l;
                    primary_key_tint = l_color;
                    found_dir = true;
                }
                let ndotl = dot(n, l);
                if l_intensity <= 0.0 || ndotl <= 0.0 {
                    continue;
                }
                let spot_shadow = u.lights[i].spot_shadow;
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    let base_slot = u32(spot_shadow.z + 0.5);
                    let cascades = clamp(u32(spot_shadow.x + 0.5), 1u, 4u);
                    if cascades > 1u {
                        shadow = sample_csm_shadow_pcf(
                            base_slot,
                            cascades,
                            in.world_pos,
                            geom_n,
                            l,
                            spot_shadow.w,
                        );
                    } else {
                        shadow = sample_shadow_pcf(
                            base_slot,
                            in.world_pos,
                            geom_n,
                            l,
                            spot_shadow.w,
                        );
                    }
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = vec3<f32>(1.0, 0.97, 0.92) * l_color * (l_intensity * 2.35 * shadow);
                lo += eval_direct_brdf(surf, l, ndotl, rad);
            } else if kind < 1.5 {
                let to_light = pos_kind.xyz - in.world_pos;
                let range = u.lights[i].dir_range.w;
                let dist2 = dot(to_light, to_light);
                if (range > 0.0 && dist2 >= range * range) || dot(n, to_light) <= 0.0 {
                    continue;
                }
                let color_int = u.lights[i].color_intensity;
                let l_intensity = color_int.w;
                if l_intensity <= 0.0 {
                    continue;
                }
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let ndotl = dot(n, l);
                if ndotl <= 0.0 {
                    continue;
                }
                let atten = distance_attenuation_sq(dist2, range);
                if atten <= 0.0 {
                    continue;
                }
                let spot_shadow = u.lights[i].spot_shadow;
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    shadow = sample_point_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        pos_kind.xyz,
                        in.world_pos,
                        geom_n,
                        l,
                        spot_shadow.w,
                    );
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * shadow);
                lo += eval_direct_brdf(surf, l, ndotl, rad);
            } else if kind < 2.5 {
                let to_light = pos_kind.xyz - in.world_pos;
                let dir_range = u.lights[i].dir_range;
                let range = dir_range.w;
                let dist2 = dot(to_light, to_light);
                if (range > 0.0 && dist2 >= range * range) || dot(n, to_light) <= 0.0 {
                    continue;
                }
                let color_int = u.lights[i].color_intensity;
                let l_intensity = color_int.w;
                if l_intensity <= 0.0 {
                    continue;
                }
                let l = to_light * inverseSqrt(max(dist2, 1e-8));
                let spot_shadow = u.lights[i].spot_shadow;
                let cos_outer = spot_shadow.y;
                let cos_theta = dot(l, normalize(dir_range.xyz));
                if cos_theta <= cos_outer {
                    continue;
                }
                let ndotl = dot(n, l);
                if ndotl <= 0.0 {
                    continue;
                }
                let atten = distance_attenuation_sq(dist2, range);
                let cos_inner = spot_shadow.x;
                let cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4), cos_theta);
                if atten * cone <= 0.0 {
                    continue;
                }
                var shadow = 1.0;
                if receive_shadow && spot_shadow.z >= -0.25 {
                    shadow = sample_shadow_pcf(
                        u32(spot_shadow.z + 0.5),
                        in.world_pos,
                        geom_n,
                        l,
                        spot_shadow.w,
                    );
                    if shadow <= 0.0 {
                        continue;
                    }
                }
                let rad = color_int.rgb * (l_intensity * 2.35 * atten * cone * shadow);
                lo += eval_direct_brdf(surf, l, ndotl, rad);
            } else {
                let color_int = u.lights[i].color_intensity;
                if color_int.w > 0.0 {
                    let up = normalize(u.lights[i].dir_range.xyz);
                    let hemi_t = dot(n, up) * 0.5 + 0.5;
                    hemi_extra += mix(u.lights[i].spot_shadow.rgb, color_int.rgb, hemi_t) * color_int.w;
                }
            }
        }

        if rim_global > 0.0 && env_scale > 0.0 {
            let fill_dir = normalize(vec3<f32>(-primary_key_dir.x * 0.8, 0.35, -primary_key_dir.z * 0.9));
            let fill_ndotl = dot(n, fill_dir);
            if fill_ndotl > 0.0 {
                let fill_rad = vec3<f32>(0.72, 0.82, 1.0) * (rim_global * 1.45 * env_scale);
                lo += eval_direct_brdf(surf, fill_dir, fill_ndotl, fill_rad);
            }
        }

        let f_env = f_schlick_roughness(ndotv, f0, roughness);
        let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        var f_cc_env = 0.0;
        if surf.has_clearcoat {
            f_cc_env = f_schlick_roughness(ndotv, vec3<f32>(0.04), cc_rough).x;
        }
        let cc_atten = 1.0 - clearcoat * f_cc_env;
        let refl = reflect(-v, n);

        let ibl_intensity = u.ibl_params.x;
        var ambient_diff = vec3<f32>(0.0);
        var env_spec = vec3<f32>(0.0);

        if ibl_intensity > 0.0 {
            let rot_n = rotate_env_y(n, u.ibl_params.y, u.ibl_params.z);
            let rot_refl = rotate_env_y(refl, u.ibl_params.y, u.ibl_params.z);
            let brdf = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vec2<f32>(ndotv, roughness), 0.0).xyz;
            let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, rot_n, 0.0).rgb * ibl_intensity;
            let prefiltered = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, roughness * 5.0).rgb * ibl_intensity;

            ambient_diff = kd_env * (1.0 - transmission) * albedo
                * (irradiance + u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = prefiltered * (f_env * brdf.x + vec3<f32>(brdf.y)) * ao * cc_atten;

            if surf.has_clearcoat {
                let cc_brdf = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vec2<f32>(ndotv, cc_rough), 0.0).xy;
                let cc_pref = textureSampleLevel(ibl_prefiltered, ibl_sampler, rot_refl, cc_rough * 5.0).rgb * ibl_intensity;
                env_spec += clearcoat * cc_pref * (0.04 * cc_brdf.x + cc_brdf.y) * ao;
            }
            if surf.has_sheen {
                let sheen_alb = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vec2<f32>(ndotv, sheen_rough), 0.0).z;
                ambient_diff += surf.sheen_scaled * sheen_alb * irradiance * ao * cc_atten;
            }
        } else {
            let hemi = mix(vec3<f32>(0.32, 0.30, 0.28), vec3<f32>(0.88, 0.92, 1.0), n.y * 0.5 + 0.5);
            ambient_diff = kd_env * (1.0 - transmission) * albedo
                * (hemi * u.ambient.rgb * u.ambient.w + hemi_extra) * ao * cc_atten;
            env_spec = studio_env(refl, primary_key_dir, primary_key_tint, roughness)
                * f_env * env_scale * ao * cc_atten;
            if surf.has_clearcoat {
                env_spec += studio_env(refl, primary_key_dir, primary_key_tint, cc_rough)
                    * (clearcoat * f_cc_env * env_scale * ao);
            }
            if surf.has_sheen {
                let sheen_alb = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vec2<f32>(ndotv, sheen_rough), 0.0).z;
                ambient_diff += surf.sheen_scaled * sheen_alb
                    * (hemi * u.ambient.rgb * max(u.ambient.w, 0.25) + vec3<f32>(0.25) * env_scale) * ao * cc_atten;
            }
        }

        var transmitted = vec3<f32>(0.0);
        if transmission > 0.001 {
            let eta = 1.0 / max(ior, 1.0);
            let raw_refr = refract(-v, n, eta);
            let refr_dir = select(-v, normalize(raw_refr), dot(raw_refr, raw_refr) > 1e-6);
            let exit_pos = in.world_pos + refr_dir * thickness;
            let refr_clip = u.view_proj * vec4<f32>(exit_pos, 1.0);
            let refr_ndc = refr_clip.xy / max(refr_clip.w, 1e-5);
            let refracted_uv = clamp(
                vec2<f32>(refr_ndc.x * 0.5 + 0.5, 0.5 - refr_ndc.y * 0.5),
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let grab_mip = clamp(roughness, 0.0, 1.0) * u.ibl_params.w;
            let grab_rgb = max(
                textureSampleLevel(transmission_grab, ibl_sampler, refracted_uv, grab_mip).rgb,
                vec3<f32>(0.0),
            );
            transmitted = grab_rgb * albedo * transmission
                * (vec3<f32>(1.0) - f_env) * (1.0 - metallic) * cc_atten;
        }

        var fresnel_rim = vec3<f32>(0.0);
        let rim_factor = rim_strength * rim_global;
        if rim_factor > 0.0 {
            fresnel_rim = pow(1.0 - ndotv, 3.5) * rim_factor
                * mix(vec3<f32>(0.55, 0.65, 0.8), albedo, metallic * 0.75) * ao;
        }

        var bevel = vec3<f32>(0.0);
        if bevel_strength > 0.0001 {
            let edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
            let ndl = max(dot(n, primary_key_dir), 0.0);
            let b = (1.0 - smoothstep(0.0, 0.07, edge)) * bevel_strength * (0.35 + 0.65 * ndl);
            bevel = mix(albedo, vec3<f32>(1.0, 0.97, 0.9), 0.45) * b;
        }

        let emissive_term = in.color_metallic.rgb * emissive_sample.rgb * (glow * 1.15);
        let hdr = ambient_diff + env_spec + transmitted + lo + fresnel_rim + bevel + emissive_term;
        if u.fog_color.w >= 0.5 {
            shaded = hdr;
        } else {
            shaded = hdr / (vec3<f32>(1.0) + hdr * 0.22);
        }
    }

    var rgb = shaded;
    let fog_near = u.env_params.w;
    let fog_range = u.counts.w;
    if fog_range > 0.0001 && in.emissive_fog_shadow.y > 0.5 {
        let dist = length(in.world_pos - u.camera_pos.xyz);
        let fog = clamp((dist - fog_near) / fog_range, 0.0, 1.0);
        rgb = mix(shaded, u.fog_color.rgb, fog);
    }
    return vec4<f32>(rgb, alpha);
}
"#;

const SKINNED_SHADOW_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
};

struct SkinnedDrawUniforms {
    joints: array<mat4x4<f32>, 64>,
    color_metallic: vec4<f32>,
    material_params: vec4<f32>,
    emissive_fog_shadow: vec4<f32>,
    uv_transform: vec4<f32>,
    physical_params: vec4<f32>,
    sheen_params: vec4<f32>,
    extra_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> light: LightUniforms;
@group(1) @binding(0) var<uniform> skin: SkinnedDrawUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

@vertex
fn vs_shadow(v: VertIn) -> @builtin(position) vec4<f32> {
    let j = min(v.joints, vec4<u32>(63u));
    let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    let w = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), v.weights / w_sum, w_sum > 1e-6);
    let skin_mat = w.x * skin.joints[j.x]
        + w.y * skin.joints[j.y]
        + w.z * skin.joints[j.z]
        + w.w * skin.joints[j.w];
    let world_pos = (skin_mat * vec4<f32>(v.pos, 1.0)).xyz;
    return light.view_proj * vec4<f32>(world_pos, 1.0);
}
"#;

#[derive(Debug)]
struct CachedSkinnedMesh {
    vertex_buf: wgpu::Buffer,
    vertex_capacity: usize,
    index_buf: wgpu::Buffer,
    index_count: u32,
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct SkinnedSceneBindGroupKey {
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    ibl_sampler: wgpu::Sampler,
    irr_view: wgpu::TextureView,
    pref_view: wgpu::TextureView,
    lut_view: wgpu::TextureView,
    grab_view: wgpu::TextureView,
}

impl SkinnedSceneBindGroupKey {
    #[inline]
    fn matches(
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

/// Renders 4-bone linear-blend skeletal [`GpuSkinVertex`] meshes with full Cook-Torrance GGX PBR
/// shading, 128 dynamic lights, 9-tap PCF shadow receiving, pooled per-character joint uniform
/// buffers, dynamic vertex updates (for morph targets), and live animated PCF shadow casting into
/// [`crate::ShadowAtlas`] tiles.
#[derive(Debug)]
pub struct SkinnedMeshPass {
    formats: TargetFormats,
    pipelines: [wgpu::RenderPipeline; 12],
    shadow_pipeline: wgpu::RenderPipeline,
    scene_bgl: wgpu::BindGroupLayout,
    skin_bgl: wgpu::BindGroupLayout,
    defaults: DefaultTextures,
    dummy_ibl: DummyIbl,
    _dummy_shadow_texture: wgpu::Texture,
    dummy_shadow_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    dummy_shadow_init_cmd: Option<wgpu::CommandBuffer>,
    uniform_buf: wgpu::Buffer,
    default_scene_bg: wgpu::BindGroup,
    cached_lit_scene_bg: Option<(SkinnedSceneBindGroupKey, wgpu::BindGroup)>,
    use_lit_scene_bg: bool,
    shadow_slot_buffers: [wgpu::Buffer; MAX_SHADOW_MAPS],
    shadow_slot_bgs: [wgpu::BindGroup; MAX_SHADOW_MAPS],
    meshes: HashMap<u64, CachedSkinnedMesh>,
    draw_pool: Vec<PooledSkinSlot>,
    prepared: Vec<PreparedSkinDraw>,
}

impl SkinnedMeshPass {
    /// Compiles all 12 blend/depth/cull PBR skinned-mesh pipeline permutations plus the depth-only
    /// skinned shadow-caster pipeline targeting `formats`.
    pub fn new(device: &wgpu::Device, formats: TargetFormats) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-skinned-mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(SKINNED_WGSL.into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-skinned-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(SKINNED_SHADOW_WGSL.into()),
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skinned-scene-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_cube_entry(4),
                sampled_cube_entry(5),
                sampled_texture_entry(6),
                sampled_texture_entry(7),
            ],
        });
        let defaults = DefaultTextures::from_device(device);
        let dummy_ibl = DummyIbl::new(device);
        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-skinned-draw-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-skinned-mesh-pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&defaults.layout), Some(&skin_bgl)],
            immediate_size: 0,
        });

        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_VERTEX_ATTRS,
        })];

        let pipelines = std::array::from_fn(|i| {
            let key = MeshPipelineKey::from_index(i);
            let compare = if key.depth_write {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::LessEqual
            };
            let cull_mode = if key.double_sided {
                None
            } else {
                Some(wgpu::Face::Back)
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-skinned-mesh-pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &color_target(formats.color, key.blend.to_blend_state()),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(key.depth_write, compare),
                multisample: formats.multisample(),
                multiview_mask: None,
                cache: None,
            })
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
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-skinned-shadow-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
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
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-skinned-scene-ub"),
            contents: bytemuck::bytes_of(&MeshUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (dummy_shadow_texture, dummy_shadow_view) =
            create_depth_texture(device, "relic-skinned-dummy-shadow", 1);
        let dummy_shadow_sampler = create_shadow_comparison_sampler(device);
        let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("relic-skinned-dummy-shadow-init"),
        });
        record_depth_clear_pass(
            &mut init_enc,
            &dummy_shadow_view,
            "relic-skinned-dummy-shadow-clear",
        );
        let dummy_shadow_init_cmd = Some(init_enc.finish());

        let default_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-skinned-default-scene-bg"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dummy_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&dummy_shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(dummy_ibl.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.irradiance_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.prefiltered_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.brdf_lut_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(dummy_ibl.grab_view()),
                },
            ],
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

        Self {
            formats,
            pipelines,
            shadow_pipeline,
            scene_bgl,
            skin_bgl,
            defaults,
            dummy_ibl,
            _dummy_shadow_texture: dummy_shadow_texture,
            dummy_shadow_view,
            dummy_shadow_sampler,
            dummy_shadow_init_cmd,
            uniform_buf,
            default_scene_bg,
            cached_lit_scene_bg: None,
            use_lit_scene_bg: false,
            shadow_slot_buffers,
            shadow_slot_bgs,
            meshes: HashMap::new(),
            draw_pool: Vec::new(),
            prepared: Vec::new(),
        }
    }

    /// Target attachment formats this pass compiles pipelines for.
    #[inline]
    pub fn formats(&self) -> TargetFormats {
        self.formats
    }

    /// Shared `@group(1)` [`DefaultTextures`] owned by this pass.
    #[inline]
    pub fn default_textures(&self) -> &DefaultTextures {
        &self.defaults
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
    /// `mesh_id`.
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
        let Some(entry) = self.meshes.get_mut(&mesh_id) else {
            return false;
        };
        if vertices.is_empty() {
            return true;
        }
        if vertices.len() <= entry.vertex_capacity {
            queue.write_buffer(&entry.vertex_buf, 0, bytemuck::cast_slice(vertices));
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

    fn flush_fallback_init(&mut self, queue: &wgpu::Queue) {
        self.defaults.ensure_uploaded(queue);
        self.dummy_ibl.ensure_initialized(queue);
        if let Some(cmd) = self.dummy_shadow_init_cmd.take() {
            queue.submit([cmd]);
        }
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
        queue: &wgpu::Queue,
        calls: &[SkinnedDrawCall<'_>],
    ) {
        self.prepared.clear();
        for (slot_idx, call) in calls.iter().enumerate() {
            self.ensure_pool_slot(device, slot_idx);
            queue.write_buffer(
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
        self.flush_fallback_init(queue);
        let scene_lighting = SceneLighting::from_legacy(lighting);
        let uniforms = MeshUniforms::from_scene_lighting(camera, &scene_lighting);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.use_lit_scene_bg = false;
        let _ = (&self.dummy_shadow_view, &self.dummy_shadow_sampler);
        self.upload_draw_list(device, queue, calls);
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
        self.flush_fallback_init(queue);
        let uniforms = MeshUniforms::from_scene_lighting_with_ibl(
            camera,
            scene_lighting,
            ibl.is_some(),
            grab_view.is_some(),
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (ibl_sampler, irr_view, pref_view, lut_view) = match ibl {
            Some(env) => (
                env.sampler(),
                env.irradiance_view(),
                env.prefiltered_view(),
                env.brdf_lut_view(),
            ),
            None => (
                self.dummy_ibl.sampler(),
                self.dummy_ibl.irradiance_view(),
                self.dummy_ibl.prefiltered_view(),
                self.dummy_ibl.brdf_lut_view(),
            ),
        };
        let active_grab = grab_view.unwrap_or_else(|| self.dummy_ibl.grab_view());

        let cache_hit = self.cached_lit_scene_bg.as_ref().is_some_and(|(key, _)| {
            key.matches(
                shadow_view,
                shadow_sampler,
                ibl_sampler,
                irr_view,
                pref_view,
                lut_view,
                active_grab,
            )
        });
        if !cache_hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-skinned-lit-scene-bg"),
                layout: &self.scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(ibl_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(irr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(pref_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(active_grab),
                    },
                ],
            });
            let key = SkinnedSceneBindGroupKey {
                shadow_view: shadow_view.clone(),
                shadow_sampler: shadow_sampler.clone(),
                ibl_sampler: ibl_sampler.clone(),
                irr_view: irr_view.clone(),
                pref_view: pref_view.clone(),
                lut_view: lut_view.clone(),
                grab_view: active_grab.clone(),
            };
            self.cached_lit_scene_bg = Some((key, bg));
        }
        self.use_lit_scene_bg = true;

        self.upload_draw_list(device, queue, calls);
    }

    /// Uploads `light_view_proj` for shadow-atlas `slot` (`0..MAX_SHADOW_MAPS`) prior to calling
    /// [`Self::draw_shadow`]. Out-of-range slot indices are ignored safely.
    pub fn upload_shadow_slot(&self, queue: &wgpu::Queue, slot: usize, light_view_proj: Mat4) {
        let Some(buf) = self.shadow_slot_buffers.get(slot) else {
            return;
        };
        let u = SkinnedShadowLightUniforms {
            view_proj: light_view_proj.to_cols_array_2d(),
        };
        queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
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
                .map_or(&self.default_scene_bg, |(_, bg)| bg)
        } else {
            &self.default_scene_bg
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
                .unwrap_or_else(|| self.defaults.bind_group());

            pass.set_pipeline(&self.pipelines[item.key.index()]);
            pass.set_bind_group(0, scene_bg, &[]);
            pass.set_bind_group(1, mat_bg, &[]);
            pass.set_bind_group(2, &self.draw_pool[item.pool_slot].bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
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
                pass.set_pipeline(&self.shadow_pipeline);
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
        assert_eq!(std::mem::size_of::<SkinnedDrawUniforms>(), 4208);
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
