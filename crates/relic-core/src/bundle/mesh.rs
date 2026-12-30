//! [`MeshData`] binary section encoder and bounds-checked decoder supporting lossless
//! [`MeshEncoding::ExactF32`] and compact 16-byte [`MeshEncoding::Quantized16`] vertex layouts.

use glam::Vec3;

use super::wire::{ByteReader, ByteWriter};
use super::{BundleEntryKind, BundleError, MeshEncoding};
use crate::geometry::{MeshData, Vertex};
use crate::raycast::Aabb;

const MESH_FLAG_HAS_AABB: u8 = 1 << 0;
const MESH_FLAG_HAS_LIGHTMAP_UVS: u8 = 1 << 1;

const INV_U16_MAX: f32 = 1.0 / (u16::MAX as f32);
const INV_I16_MAX: f32 = 1.0 / (i16::MAX as f32);

/// Lightweight mesh metadata summary read from a `.relicpack` mesh section header without
/// allocating vertex or index buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSectionInfo {
    /// Vertex storage format (`ExactF32` or `Quantized16`).
    pub encoding: MeshEncoding,
    /// Number of vertices in the mesh.
    pub vertex_count: u32,
    /// Number of triangles (`index_count / 3`).
    pub triangle_count: u32,
    /// Whether a second lightmap UV channel is stored.
    pub has_lightmap_uvs: bool,
    /// Precomputed local-space bounding box, when non-empty.
    pub local_aabb: Option<Aabb>,
}

#[inline]
fn quantize_unorm16(val: f32, min: f32, extent: f32) -> u16 {
    if extent <= 1e-20 {
        return 0;
    }
    let t = ((val - min) / extent).clamp(0.0, 1.0);
    (t * f32::from(u16::MAX)).round() as u16
}

#[inline]
fn dequantize_unorm16(q: u16, min: f32, extent: f32) -> f32 {
    min + (f32::from(q) * INV_U16_MAX) * extent
}

#[inline]
fn oct_encode_snorm16(normal: [f32; 3]) -> [i16; 2] {
    let v = Vec3::from(normal).normalize_or(Vec3::Y);
    let inv_l1 = 1.0 / (v.x.abs() + v.y.abs() + v.z.abs()).max(1e-8);
    let mut ox = v.x * inv_l1;
    let mut oy = v.y * inv_l1;
    if v.z < 0.0 {
        let wx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let wy = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = wx;
        oy = wy;
    }
    let scale = f32::from(i16::MAX);
    [
        (ox.clamp(-1.0, 1.0) * scale).round() as i16,
        (oy.clamp(-1.0, 1.0) * scale).round() as i16,
    ]
}

#[inline]
fn oct_decode_snorm16([qx, qy]: [i16; 2]) -> [f32; 3] {
    let ox = (f32::from(qx) * INV_I16_MAX).clamp(-1.0, 1.0);
    let oy = (f32::from(qy) * INV_I16_MAX).clamp(-1.0, 1.0);
    let mut vx = ox;
    let mut vy = oy;
    let vz = 1.0 - ox.abs() - oy.abs();
    if vz < 0.0 {
        vx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        vy = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    Vec3::new(vx, vy, vz).normalize_or(Vec3::Y).to_array()
}

fn uv_bounds(uvs: impl Iterator<Item = [f32; 2]>) -> Result<([f32; 2], [f32; 2]), BundleError> {
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let mut any = false;
    for [u, v] in uvs {
        if !(u.is_finite() && v.is_finite()) {
            return Err(BundleError::InvalidInput(
                "Quantized16 mesh encoding requires finite UV coordinates".into(),
            ));
        }
        any = true;
        lo[0] = lo[0].min(u);
        lo[1] = lo[1].min(v);
        hi[0] = hi[0].max(u);
        hi[1] = hi[1].max(v);
    }
    if !any {
        return Ok(([0.0, 0.0], [0.0, 0.0]));
    }
    let ext = [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0)];
    if !(ext[0].is_finite() && ext[1].is_finite()) {
        return Err(BundleError::InvalidInput(
            "Quantized16 mesh UV extent overflowed finite f32".into(),
        ));
    }
    Ok((lo, ext))
}

pub(super) fn encode_mesh(mesh: &MeshData, encoding: MeshEncoding) -> Result<Vec<u8>, BundleError> {
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(BundleError::InvalidInput(format!(
            "mesh index count {} is not a multiple of 3",
            mesh.indices.len()
        )));
    }
    if mesh.vertices.len() > u32::MAX as usize || mesh.indices.len() > u32::MAX as usize {
        return Err(BundleError::InvalidInput(
            "mesh vertex or index count exceeds u32::MAX".into(),
        ));
    }
    for &idx in &mesh.indices {
        if (idx as usize) >= mesh.vertices.len() {
            return Err(BundleError::InvalidInput(format!(
                "mesh triangle index {idx} out of bounds for {} vertices",
                mesh.vertices.len()
            )));
        }
    }

    let aabb = mesh
        .local_aabb()
        .filter(|b| b.min.is_finite() && b.max.is_finite() && b.min.cmple(b.max).all());
    let has_lm = mesh.has_lightmap_uvs();
    let mut flags = 0_u8;
    if aabb.is_some() {
        flags |= MESH_FLAG_HAS_AABB;
    }
    if has_lm {
        flags |= MESH_FLAG_HAS_LIGHTMAP_UVS;
    }

    let vert_stride = match encoding {
        MeshEncoding::ExactF32 => 32,
        MeshEncoding::Quantized16 => 16,
    };
    let est_cap = 48 + mesh.vertices.len() * vert_stride + mesh.indices.len() * 2;
    let mut w = ByteWriter::with_capacity(est_cap);

    w.write_u8(encoding as u8);
    w.write_u8(flags);
    w.write_u16(0);
    w.write_u32(mesh.vertices.len() as u32);
    w.write_u32(mesh.indices.len() as u32);

    if let Some(bounds) = aabb {
        w.write_f32_3(bounds.min.to_array());
        w.write_f32_3(bounds.max.to_array());
    }

    match encoding {
        MeshEncoding::ExactF32 => {
            for v in &mesh.vertices {
                w.write_f32_3(v.pos);
                w.write_f32_3(v.normal);
                w.write_f32_2(v.uv);
            }
            if has_lm {
                for &lm in &mesh.lightmap_uvs {
                    w.write_f32_2(lm);
                }
            }
        }
        MeshEncoding::Quantized16 => {
            for v in &mesh.vertices {
                if !Vec3::from(v.pos).is_finite() || !Vec3::from(v.normal).is_finite() {
                    return Err(BundleError::InvalidInput(
                        "Quantized16 mesh encoding requires finite vertex positions and normals"
                            .into(),
                    ));
                }
            }
            let (pos_min, pos_ext) = match aabb {
                Some(b) => {
                    let ext = (b.max - b.min).max(Vec3::ZERO);
                    if !ext.is_finite() {
                        return Err(BundleError::InvalidInput(
                            "Quantized16 position extent overflowed finite f32".into(),
                        ));
                    }
                    (b.min.to_array(), ext.to_array())
                }
                None => ([0.0; 3], [0.0; 3]),
            };
            let (uv_min, uv_ext) = uv_bounds(mesh.vertices.iter().map(|v| v.uv))?;
            w.write_f32_3(pos_min);
            w.write_f32_3(pos_ext);
            w.write_f32_2(uv_min);
            w.write_f32_2(uv_ext);

            for v in &mesh.vertices {
                w.write_u16(quantize_unorm16(v.pos[0], pos_min[0], pos_ext[0]));
                w.write_u16(quantize_unorm16(v.pos[1], pos_min[1], pos_ext[1]));
                w.write_u16(quantize_unorm16(v.pos[2], pos_min[2], pos_ext[2]));
                let [nx, ny] = oct_encode_snorm16(v.normal);
                w.write_i16(nx);
                w.write_i16(ny);
                w.write_u16(quantize_unorm16(v.uv[0], uv_min[0], uv_ext[0]));
                w.write_u16(quantize_unorm16(v.uv[1], uv_min[1], uv_ext[1]));
                w.write_u16(0);
            }

            if has_lm {
                let (lm_min, lm_ext) = uv_bounds(mesh.lightmap_uvs.iter().copied())?;
                w.write_f32_2(lm_min);
                w.write_f32_2(lm_ext);
                for &lm in &mesh.lightmap_uvs {
                    w.write_u16(quantize_unorm16(lm[0], lm_min[0], lm_ext[0]));
                    w.write_u16(quantize_unorm16(lm[1], lm_min[1], lm_ext[1]));
                }
            }
        }
    }

    for &idx in &mesh.indices {
        w.write_u16(idx);
    }

    Ok(w.into_inner())
}

pub(super) fn inspect_mesh_header(bytes: &[u8]) -> Result<MeshSectionInfo, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Mesh);
    let enc_raw = r.read_u8()?;
    let Some(encoding) = MeshEncoding::from_u8(enc_raw) else {
        return Err(r.corrupt(format!("unknown mesh encoding tag {enc_raw}")));
    };
    let flags = r.read_u8()?;
    let reserved = r.read_u16()?;
    if reserved != 0 || (flags & !(MESH_FLAG_HAS_AABB | MESH_FLAG_HAS_LIGHTMAP_UVS)) != 0 {
        return Err(r.corrupt("unsupported mesh flags or non-zero reserved field"));
    }
    let vertex_count = r.read_u32()?;
    let index_count = r.read_u32()?;
    if !index_count.is_multiple_of(3) {
        return Err(r.corrupt(format!("index_count {index_count} is not a multiple of 3")));
    }
    let local_aabb = if flags & MESH_FLAG_HAS_AABB != 0 {
        let min = Vec3::from(r.read_f32_3()?);
        let max = Vec3::from(r.read_f32_3()?);
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Err(r.corrupt("invalid precomputed mesh AABB"));
        }
        Some(Aabb::new(min, max))
    } else {
        None
    };
    Ok(MeshSectionInfo {
        encoding,
        vertex_count,
        triangle_count: index_count / 3,
        has_lightmap_uvs: flags & MESH_FLAG_HAS_LIGHTMAP_UVS != 0,
        local_aabb,
    })
}

pub(super) fn decode_mesh(bytes: &[u8]) -> Result<MeshData, BundleError> {
    let mut r = ByteReader::new(bytes, BundleEntryKind::Mesh);
    let enc_raw = r.read_u8()?;
    let Some(encoding) = MeshEncoding::from_u8(enc_raw) else {
        return Err(r.corrupt(format!("unknown mesh encoding tag {enc_raw}")));
    };
    let flags = r.read_u8()?;
    let reserved = r.read_u16()?;
    if reserved != 0 || (flags & !(MESH_FLAG_HAS_AABB | MESH_FLAG_HAS_LIGHTMAP_UVS)) != 0 {
        return Err(r.corrupt("unsupported mesh flags or non-zero reserved field"));
    }

    let vcount = r.read_u32()? as usize;
    let icount = r.read_u32()? as usize;
    if !icount.is_multiple_of(3) {
        return Err(r.corrupt(format!("index_count {icount} is not divisible by 3")));
    }
    if icount > 0 && vcount == 0 {
        return Err(r.corrupt("non-empty index buffer on 0-vertex mesh"));
    }

    let has_aabb = flags & MESH_FLAG_HAS_AABB != 0;
    let has_lm = flags & MESH_FLAG_HAS_LIGHTMAP_UVS != 0;
    if vcount == 0 && (has_aabb || has_lm) {
        return Err(r.corrupt("empty mesh cannot declare AABB or lightmap UVs"));
    }

    let precomputed_aabb = if has_aabb {
        let min = Vec3::from(r.read_f32_3()?);
        let max = Vec3::from(r.read_f32_3()?);
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Err(r.corrupt("invalid precomputed mesh AABB"));
        }
        Some(Aabb::new(min, max))
    } else {
        None
    };

    let mut vertices = Vec::new();
    let mut lightmap_uvs = Vec::new();

    match encoding {
        MeshEncoding::ExactF32 => {
            r.ensure_items(vcount, 32)?;
            vertices.reserve_exact(vcount);
            for _ in 0..vcount {
                let pos = r.read_f32_3()?;
                let normal = r.read_f32_3()?;
                let uv = r.read_f32_2()?;
                vertices.push(Vertex::new(pos, normal, uv));
            }
            if has_lm {
                r.ensure_items(vcount, 8)?;
                lightmap_uvs.reserve_exact(vcount);
                for _ in 0..vcount {
                    lightmap_uvs.push(r.read_f32_2()?);
                }
            }
        }
        MeshEncoding::Quantized16 => {
            let pos_min = [
                r.read_finite_f32()?,
                r.read_finite_f32()?,
                r.read_finite_f32()?,
            ];
            let pos_ext = [
                r.read_finite_f32()?,
                r.read_finite_f32()?,
                r.read_finite_f32()?,
            ];
            let uv_min = [r.read_finite_f32()?, r.read_finite_f32()?];
            let uv_ext = [r.read_finite_f32()?, r.read_finite_f32()?];
            if pos_ext.iter().any(|&e| e < 0.0) || uv_ext.iter().any(|&e| e < 0.0) {
                return Err(r.corrupt("negative quantization extent"));
            }

            r.ensure_items(vcount, 16)?;
            vertices.reserve_exact(vcount);
            for _ in 0..vcount {
                let px = r.read_u16()?;
                let py = r.read_u16()?;
                let pz = r.read_u16()?;
                let nx = r.read_i16()?;
                let ny = r.read_i16()?;
                let u = r.read_u16()?;
                let v = r.read_u16()?;
                let pad = r.read_u16()?;
                if pad != 0 {
                    return Err(r.corrupt("non-zero Quantized16 vertex padding"));
                }
                let pos = [
                    dequantize_unorm16(px, pos_min[0], pos_ext[0]),
                    dequantize_unorm16(py, pos_min[1], pos_ext[1]),
                    dequantize_unorm16(pz, pos_min[2], pos_ext[2]),
                ];
                let normal = oct_decode_snorm16([nx, ny]);
                let uv = [
                    dequantize_unorm16(u, uv_min[0], uv_ext[0]),
                    dequantize_unorm16(v, uv_min[1], uv_ext[1]),
                ];
                vertices.push(Vertex::new(pos, normal, uv));
            }

            if has_lm {
                let lm_min = [r.read_finite_f32()?, r.read_finite_f32()?];
                let lm_ext = [r.read_finite_f32()?, r.read_finite_f32()?];
                if lm_ext[0] < 0.0 || lm_ext[1] < 0.0 {
                    return Err(r.corrupt("negative lightmap UV quantization extent"));
                }
                r.ensure_items(vcount, 4)?;
                lightmap_uvs.reserve_exact(vcount);
                for _ in 0..vcount {
                    let lu = r.read_u16()?;
                    let lv = r.read_u16()?;
                    lightmap_uvs.push([
                        dequantize_unorm16(lu, lm_min[0], lm_ext[0]),
                        dequantize_unorm16(lv, lm_min[1], lm_ext[1]),
                    ]);
                }
            }
        }
    }

    r.ensure_items(icount, 2)?;
    let mut indices = Vec::with_capacity(icount);
    for _ in 0..icount {
        let idx = r.read_u16()?;
        if (idx as usize) >= vcount {
            return Err(r.corrupt(format!(
                "triangle index {idx} out of bounds for {vcount} vertices"
            )));
        }
        indices.push(idx);
    }
    r.finish()?;

    Ok(MeshData::from_cooked_parts(
        vertices,
        indices,
        lightmap_uvs,
        precomputed_aabb,
    ))
}
