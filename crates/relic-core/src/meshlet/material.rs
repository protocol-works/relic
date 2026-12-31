//! Multi-material visibility-buffer GPU material descriptor ([`GpuMeshletMaterial`]), tile
//! shading classes ([`MeshletMaterialClass`]), procedural micro-detail modes
//! ([`MeshletMicroDetail`]), and debug visualization modes ([`MeshletVisDebugMode`]).

use bytemuck::{Pod, Zeroable};

use crate::color::{hex_rgb, srgb_to_linear};
use crate::material::StandardMaterial;

/// Number of tile-classified deferred visibility-buffer material shading classes.
pub const NUM_MESHLET_MATERIAL_CLASSES: usize = 3;

/// Material shading class evaluated by the `16×16` visibility-buffer tile classifier to compact
/// occupied screen tiles into specialized deferred shading dispatches.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshletMaterialClass {
    /// Single-lobe opaque Cook-Torrance GGX dielectric or conductor (`0`).
    #[default]
    OpaquePbr = 0,
    /// Dual-lobe base PBR + dielectric clearcoat lacquer layer (`1`).
    ClearcoatMetal = 1,
    /// Emissive radiance + procedural micro-detail surface (`2`).
    EmissiveDetail = 2,
}

impl MeshletMaterialClass {
    /// Numeric GPU discriminant (`0..=2`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Decodes a numeric GPU discriminant, clamping unknown values to [`Self::OpaquePbr`].
    #[inline]
    #[must_use]
    pub const fn from_u32(value: u32) -> Self {
        match value {
            1 => Self::ClearcoatMetal,
            2 => Self::EmissiveDetail,
            _ => Self::OpaquePbr,
        }
    }
}

/// Analytical derivative-filtered procedural micro-detail pattern evaluated on
/// [`GpuMeshletMaterial`] surfaces with zero texture-fetch bandwidth.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshletMicroDetail {
    /// Smooth unperturbed PBR surface (`0`).
    #[default]
    None = 0,
    /// Procedural marble veining and fine travertine stone grain (`1`).
    StoneVeins = 1,
    /// Anisotropic fluted / brushed metallic micro-facets (`2`).
    FlutedMetal = 2,
    /// Carved architectural filigree bands modulating emissive radiance (`3`).
    EmissiveFiligree = 3,
}

impl MeshletMicroDetail {
    /// Numeric GPU discriminant (`0..=3`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Decodes a numeric GPU discriminant, clamping unknown values to [`Self::None`].
    #[inline]
    #[must_use]
    pub const fn from_u32(value: u32) -> Self {
        match value {
            1 => Self::StoneVeins,
            2 => Self::FlutedMetal,
            3 => Self::EmissiveFiligree,
            _ => Self::None,
        }
    }
}

/// Debug visualization modes for the Nanite-style meshlet visibility-buffer & cluster pipeline.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshletVisDebugMode {
    /// Full physically-based multi-material deferred shading (`0`).
    #[default]
    Shaded = 0,
    /// Deterministic false-color visualization per surviving meshlet cluster and LOD level (`1`).
    Clusters = 1,
    /// High-contrast false-color visualization per individual micro-triangle with barycentric edge
    /// outlines (`2`).
    Triangles = 2,
    /// `16×16` screen-tile material classification heatmap displaying active
    /// [`MeshletMaterialClass`] bitmasks and tile borders (`3`).
    MaterialTiles = 3,
}

impl MeshletVisDebugMode {
    /// Numeric GPU discriminant (`0..=3`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Decodes a numeric GPU discriminant, clamping unknown values to [`Self::Shaded`].
    #[inline]
    #[must_use]
    pub const fn from_u32(value: u32) -> Self {
        match value {
            1 => Self::Clusters,
            2 => Self::Triangles,
            3 => Self::MaterialTiles,
            _ => Self::Shaded,
        }
    }
}

/// `64`-byte (`4 × 16` B, 16-byte aligned) GPU material descriptor indexed by per-instance
/// `material_index` in the visibility-buffer tile classifier and deferred/forward meshlet shaders.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshletMaterial {
    /// Linear RGB base color (diffuse albedo for dielectrics, `F0` tint for metals).
    pub albedo: [f32; 3],
    /// Perceptual surface roughness in `0.04..=1.0`.
    pub roughness: f32,
    /// Linear RGB self-illumination radiance.
    pub emissive: [f32; 3],
    /// Metallic factor in `0.0..=1.0`.
    pub metallic: f32,
    /// Secondary clearcoat lacquer intensity in `0.0..=1.0`.
    pub clearcoat: f32,
    /// Perceptual clearcoat roughness in `0.04..=1.0`.
    pub clearcoat_roughness: f32,
    /// Tile shading class (`0 = OpaquePbr`, `1 = ClearcoatMetal`, `2 = EmissiveDetail`).
    pub material_class: u32,
    /// Procedural micro-detail mode ([`MeshletMicroDetail::as_u32`]).
    pub detail_kind: u32,
    /// `[detail_scale, detail_strength, detail_normal_amp, dielectric_ior]`.
    pub detail_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMeshletMaterial>() == 64);
const _: () = assert!(std::mem::align_of::<GpuMeshletMaterial>() == 16);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, albedo) == 0);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, roughness) == 12);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, emissive) == 16);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, metallic) == 28);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, clearcoat) == 32);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, clearcoat_roughness) == 36);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, material_class) == 40);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, detail_kind) == 44);
const _: () = assert!(std::mem::offset_of!(GpuMeshletMaterial, detail_params) == 48);

impl Default for GpuMeshletMaterial {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl GpuMeshletMaterial {
    /// Neutral matte dielectric [`MeshletMaterialClass::OpaquePbr`] preset.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            albedo: [0.8, 0.8, 0.8],
            roughness: 0.45,
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.08,
            material_class: MeshletMaterialClass::OpaquePbr.as_u32(),
            detail_kind: MeshletMicroDetail::None.as_u32(),
            detail_params: [4.0, 0.0, 0.0, 1.5],
        }
    }

    /// Converts a [`StandardMaterial`] into a [`GpuMeshletMaterial`], automatically selecting its
    /// [`MeshletMaterialClass`] from emissive and clearcoat intensities.
    #[must_use]
    pub fn from_standard_material(mat: &StandardMaterial) -> Self {
        let glow = if mat.emissive.is_finite() && mat.emissive > 0.0 {
            mat.emissive * 1.15
        } else {
            0.0
        };
        let emissive = [
            mat.color[0] * glow,
            mat.color[1] * glow,
            mat.color[2] * glow,
        ];
        let clearcoat = mat.clearcoat.clamp(0.0, 1.0);
        let class = if glow > 1e-3 && (emissive[0] + emissive[1] + emissive[2]) > 1e-4 {
            MeshletMaterialClass::EmissiveDetail
        } else if clearcoat > 1e-3 {
            MeshletMaterialClass::ClearcoatMetal
        } else {
            MeshletMaterialClass::OpaquePbr
        };
        Self {
            albedo: mat.color,
            roughness: mat.roughness.clamp(0.04, 1.0),
            emissive,
            metallic: mat.metallic.clamp(0.0, 1.0),
            clearcoat,
            clearcoat_roughness: mat.clearcoat_roughness.clamp(0.04, 1.0),
            material_class: class.as_u32(),
            detail_kind: MeshletMicroDetail::None.as_u32(),
            detail_params: [4.0, 0.0, 0.0, mat.ior.clamp(1.0, 2.5)],
        }
    }

    /// Builds an [`MeshletMaterialClass::OpaquePbr`] material from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn opaque_pbr_hex(albedo_hex: u32, roughness: f32, metallic: f32) -> Self {
        Self::new()
            .with_albedo_hex(albedo_hex)
            .with_roughness(roughness)
            .with_metallic(metallic)
            .with_material_class(MeshletMaterialClass::OpaquePbr)
    }

    /// Builds a [`MeshletMaterialClass::ClearcoatMetal`] material from an sRGB `0xRRGGBB` hex color.
    #[must_use]
    pub fn clearcoat_metal_hex(
        albedo_hex: u32,
        roughness: f32,
        metallic: f32,
        clearcoat: f32,
        clearcoat_roughness: f32,
    ) -> Self {
        Self::new()
            .with_albedo_hex(albedo_hex)
            .with_roughness(roughness)
            .with_metallic(metallic)
            .with_clearcoat(clearcoat, clearcoat_roughness)
            .with_material_class(MeshletMaterialClass::ClearcoatMetal)
    }

    /// Builds an [`MeshletMaterialClass::EmissiveDetail`] material from sRGB base & emissive colors.
    #[must_use]
    pub fn emissive_detail_hex(
        albedo_hex: u32,
        emissive_hex: u32,
        emissive_intensity: f32,
        roughness: f32,
    ) -> Self {
        Self::new()
            .with_albedo_hex(albedo_hex)
            .with_emissive_hex(emissive_hex, emissive_intensity)
            .with_roughness(roughness)
            .with_material_class(MeshletMaterialClass::EmissiveDetail)
    }

    /// Sets linear RGB base albedo.
    #[inline]
    #[must_use]
    pub const fn with_albedo(mut self, albedo: [f32; 3]) -> Self {
        self.albedo = albedo;
        self
    }

    /// Sets base albedo from an sRGB `0xRRGGBB` hex literal (decoded to linear RGB).
    #[inline]
    #[must_use]
    pub fn with_albedo_hex(mut self, hex: u32) -> Self {
        self.albedo = srgb_to_linear(hex_rgb(hex));
        self
    }

    /// Sets perceptual roughness (`0.04..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness.clamp(0.04, 1.0);
        self
    }

    /// Sets metallic factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self
    }

    /// Sets linear RGB emissive radiance (automatically upgrading `OpaquePbr` to
    /// [`MeshletMaterialClass::EmissiveDetail`] when non-zero).
    #[inline]
    #[must_use]
    pub const fn with_emissive(mut self, emissive: [f32; 3]) -> Self {
        self.emissive = emissive;
        if (emissive[0] > 1e-4 || emissive[1] > 1e-4 || emissive[2] > 1e-4)
            && self.material_class == MeshletMaterialClass::OpaquePbr.as_u32()
        {
            self.material_class = MeshletMaterialClass::EmissiveDetail.as_u32();
        }
        self
    }

    /// Sets emissive radiance from an sRGB `0xRRGGBB` hex literal multiplied by `intensity`.
    #[inline]
    #[must_use]
    pub fn with_emissive_hex(mut self, hex: u32, intensity: f32) -> Self {
        let lin = srgb_to_linear(hex_rgb(hex));
        let s = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        self.emissive = [lin[0] * s, lin[1] * s, lin[2] * s];
        if s > 1e-4 && self.material_class == MeshletMaterialClass::OpaquePbr.as_u32() {
            self.material_class = MeshletMaterialClass::EmissiveDetail.as_u32();
        }
        self
    }

    /// Sets clearcoat intensity (`0.0..=1.0`) and clearcoat perceptual roughness (`0.04..=1.0`),
    /// automatically upgrading `OpaquePbr` to [`MeshletMaterialClass::ClearcoatMetal`] when
    /// `clearcoat > 0.0`.
    #[inline]
    #[must_use]
    pub const fn with_clearcoat(mut self, clearcoat: f32, clearcoat_roughness: f32) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self.clearcoat_roughness = clearcoat_roughness.clamp(0.04, 1.0);
        if self.clearcoat > 1e-4 && self.material_class == MeshletMaterialClass::OpaquePbr.as_u32()
        {
            self.material_class = MeshletMaterialClass::ClearcoatMetal.as_u32();
        }
        self
    }

    /// Sets the explicit tile shading [`MeshletMaterialClass`].
    #[inline]
    #[must_use]
    pub const fn with_material_class(mut self, class: MeshletMaterialClass) -> Self {
        self.material_class = class.as_u32();
        self
    }

    /// Configures analytical derivative-clamped procedural micro-detail parameters.
    #[inline]
    #[must_use]
    pub const fn with_micro_detail(
        mut self,
        kind: MeshletMicroDetail,
        scale: f32,
        strength: f32,
        normal_amplitude: f32,
    ) -> Self {
        self.detail_kind = kind.as_u32();
        self.detail_params = [
            scale,
            strength.clamp(0.0, 2.0),
            normal_amplitude.clamp(0.0, 2.0),
            self.detail_params[3],
        ];
        self
    }

    /// Sets dielectric index of refraction (`1.0..=2.5`, default `1.5`).
    #[inline]
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.detail_params[3] = ior.clamp(1.0, 2.5);
        self
    }

    /// Returns the decoded [`MeshletMaterialClass`].
    #[inline]
    #[must_use]
    pub const fn class(&self) -> MeshletMaterialClass {
        MeshletMaterialClass::from_u32(self.material_class)
    }

    /// Converts this [`GpuMeshletMaterial`] into an equivalent [`StandardMaterial`] for CPU
    /// fallback or non-storage-buffer forward draws.
    #[must_use]
    pub fn to_standard_material(&self) -> StandardMaterial {
        let max_albedo = self.albedo.into_iter().fold(0.0_f32, f32::max).max(1e-3);
        let max_emissive = self.emissive.into_iter().fold(0.0_f32, f32::max);
        let approx_glow = if max_emissive > 1e-4 {
            (max_emissive / (max_albedo * 1.15)).min(32.0)
        } else {
            0.0
        };
        let mut mat = StandardMaterial::new(self.albedo, self.metallic, self.roughness)
            .with_emissive(approx_glow);
        mat.clearcoat = self.clearcoat.clamp(0.0, 1.0);
        mat.clearcoat_roughness = self.clearcoat_roughness.clamp(0.04, 1.0);
        mat.ior = self.detail_params[3].clamp(1.0, 2.5);
        mat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_meshlet_material_layout_and_class_inference() {
        assert_eq!(std::mem::size_of::<GpuMeshletMaterial>(), 64);
        assert_eq!(std::mem::align_of::<GpuMeshletMaterial>(), 16);

        let opaque = GpuMeshletMaterial::opaque_pbr_hex(0xe8dfd2, 0.42, 0.0).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            8.0,
            0.35,
            0.25,
        );
        assert_eq!(opaque.class(), MeshletMaterialClass::OpaquePbr);
        assert_eq!(opaque.detail_kind, MeshletMicroDetail::StoneVeins.as_u32());

        let coated = GpuMeshletMaterial::clearcoat_metal_hex(0xdca64e, 0.22, 0.95, 0.9, 0.07);
        assert_eq!(coated.class(), MeshletMaterialClass::ClearcoatMetal);

        let emissive = GpuMeshletMaterial::emissive_detail_hex(0x2a1a10, 0xff9d2e, 3.0, 0.3);
        assert_eq!(emissive.class(), MeshletMaterialClass::EmissiveDetail);
        assert!(emissive.emissive[0] > 1.5);

        let std_coat = StandardMaterial::metal_hex(0xc88d48, 0.25).with_clearcoat(0.8, 0.08);
        assert_eq!(
            GpuMeshletMaterial::from_standard_material(&std_coat).class(),
            MeshletMaterialClass::ClearcoatMetal
        );
    }
}
