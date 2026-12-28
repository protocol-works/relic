//! Strip-tiled `(u, v)` carrier grid construction and fragment-profile indexing for
//! [`super::VatMeshPass`].

use wgpu::util::DeviceExt;

use super::{GpuVatCarrierVertex, VatCarrierKey, VatEvalMode};
use crate::mesh::MeshPipelineKey;

/// Vertical quad-strip width for carrier grid index buffers, keeping the post-transform vertex
/// cache working set to `2 * (VAT_INDEX_STRIP_WIDTH + 1) = 18` vertices instead of `2 * sub_cols`.
const VAT_INDEX_STRIP_WIDTH: usize = 8;

#[derive(Debug)]
pub(super) struct CachedCarrierGpu {
    pub(super) vertex_buf: wgpu::Buffer,
    pub(super) index_buf: wgpu::Buffer,
    pub(super) index_format: wgpu::IndexFormat,
    pub(super) index_count: u32,
    pub(super) last_used_frame: u64,
}

/// Internal fragment-shading specialization for [`super::VatMeshPass`], matching the lean PBR
/// permutations of [`crate::InstancedMeshPass`] while preserving identical visual output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum VatFragmentProfile {
    /// Untextured, unlightmapped solid `StandardMaterial` (`@group(0)` scene + `@group(1)` VAT,
    /// `6` varyings, `7` instance attributes, isotropic `LeanBrdfSurface`, zero `discard`).
    LeanUntextured,
    /// Textured or lightmapped solid `StandardMaterial` (`7` varyings, `8` instance attributes,
    /// isotropic `LeanBrdfSurface`, zero `discard`).
    LeanTexturedSolid,
    /// Textured `StandardMaterial` with alpha-cutout, alpha-to-coverage, or LOD cross-fade.
    LeanTextured,
    /// Full `PhysicalMaterial` BRDF without alpha-cutout or LOD cross-fade (zero `discard`).
    FullPhysicalSolid,
    /// Full `PhysicalMaterial` BRDF with alpha-cutout, alpha-to-coverage, or LOD cross-fade.
    #[default]
    FullPhysical,
}

impl VatFragmentProfile {
    pub(super) const SHADER_VARIANTS_PER_EVAL: usize = 7;
    pub(super) const TOTAL_SHADERS: usize = Self::SHADER_VARIANTS_PER_EVAL * 2;
    pub(super) const TOTAL_PIPELINES: usize = Self::TOTAL_SHADERS * MeshPipelineKey::KEY_COUNT;

    #[inline]
    pub(super) const fn shader_slot(self, coverage: bool, eval_mode: VatEvalMode) -> usize {
        let base = match self {
            Self::LeanUntextured => 0,
            Self::LeanTexturedSolid => 1,
            Self::LeanTextured => 2 + coverage as usize,
            Self::FullPhysicalSolid => 4,
            Self::FullPhysical => 5 + coverage as usize,
        };
        base + eval_mode.index() * Self::SHADER_VARIANTS_PER_EVAL
    }

    /// Returns the most general profile needed to shade both `self` and `other` in one draw.
    #[inline]
    pub(crate) const fn merge(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

/// Builds a strip-tiled `(u, v)` carrier grid on `device`, using `Uint16` indices whenever the
/// grid fits within `u16::MAX` vertices.
pub(super) fn build_carrier_gpu(
    device: &wgpu::Device,
    key: VatCarrierKey,
    frame: u64,
) -> CachedCarrierGpu {
    let sc = key.sub_cols.max(2) as usize;
    let sr = key.sub_rows.max(2) as usize;
    let inv_u = 1.0 / (sc - 1) as f32;
    let inv_v = 1.0 / (sr - 1) as f32;

    let mut verts = Vec::with_capacity(sc * sr);
    for r in 0..sr {
        let v = r as f32 * inv_v;
        for c in 0..sc {
            let u = c as f32 * inv_u;
            verts.push(GpuVatCarrierVertex { uv: [u, v] });
        }
    }

    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-vat-carrier-vb"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_count = ((sc - 1) * (sr - 1) * 6) as u32;
    let (index_buf, index_format) = if verts.len() <= usize::from(u16::MAX) {
        let mut indices = Vec::with_capacity(index_count as usize);
        for c_tile in (0..(sc - 1)).step_by(VAT_INDEX_STRIP_WIDTH) {
            let c_end = (c_tile + VAT_INDEX_STRIP_WIDTH).min(sc - 1);
            for r in 0..(sr - 1) {
                for c in c_tile..c_end {
                    let i00 = (r * sc + c) as u16;
                    let i10 = i00 + 1;
                    let i01 = ((r + 1) * sc + c) as u16;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
        }
        (
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-vat-carrier-ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            wgpu::IndexFormat::Uint16,
        )
    } else {
        let mut indices = Vec::with_capacity(index_count as usize);
        for c_tile in (0..(sc - 1)).step_by(VAT_INDEX_STRIP_WIDTH) {
            let c_end = (c_tile + VAT_INDEX_STRIP_WIDTH).min(sc - 1);
            for r in 0..(sr - 1) {
                for c in c_tile..c_end {
                    let i00 = (r * sc + c) as u32;
                    let i10 = i00 + 1;
                    let i01 = ((r + 1) * sc + c) as u32;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
        }
        (
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relic-vat-carrier-ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            wgpu::IndexFormat::Uint32,
        )
    };
    CachedCarrierGpu {
        vertex_buf,
        index_buf,
        index_format,
        index_count,
        last_used_frame: frame,
    }
}
