//! glTF 2.0 bufferView / accessor decoding and geometry helpers.

use std::borrow::Cow;

use glam::{Mat4, Vec3};

use super::{
    AssetError, COMPONENT_F32, COMPONENT_I8, COMPONENT_I16, COMPONENT_U8, COMPONENT_U16,
    COMPONENT_U32,
};
use crate::texture::{TextureFilter, TextureWrap};

#[derive(Clone, Copy)]
pub(super) struct BufferViewDef {
    pub(super) buffer: usize,
    pub(super) byte_offset: usize,
    pub(super) byte_length: usize,
    pub(super) byte_stride: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AccessorKind {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
    Mat2,
    Mat3,
    Mat4,
}

impl AccessorKind {
    pub(super) fn from_str(s: &str) -> Option<Self> {
        match s {
            "SCALAR" => Some(Self::Scalar),
            "VEC2" => Some(Self::Vec2),
            "VEC3" => Some(Self::Vec3),
            "VEC4" => Some(Self::Vec4),
            "MAT2" => Some(Self::Mat2),
            "MAT3" => Some(Self::Mat3),
            "MAT4" => Some(Self::Mat4),
            _ => None,
        }
    }

    const fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 | Self::Mat2 => 4,
            Self::Mat3 => 9,
            Self::Mat4 => 16,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AccessorDef {
    pub(super) buffer_view: Option<usize>,
    pub(super) byte_offset: usize,
    pub(super) component_type: u32,
    pub(super) normalized: bool,
    pub(super) count: usize,
    pub(super) kind: AccessorKind,
}

pub(super) fn component_byte_size(component_type: u32) -> Result<usize, AssetError> {
    match component_type {
        COMPONENT_I8 | COMPONENT_U8 => Ok(1),
        COMPONENT_I16 | COMPONENT_U16 => Ok(2),
        COMPONENT_U32 | COMPONENT_F32 => Ok(4),
        other => Err(AssetError::InvalidAccessor(format!(
            "unsupported componentType {other}"
        ))),
    }
}

pub(super) fn buffer_view_slice<'a>(
    buffers: &'a [Cow<'a, [u8]>],
    views: &[BufferViewDef],
    view_idx: usize,
) -> Result<(&'a [u8], Option<usize>), AssetError> {
    let view = views.get(view_idx).ok_or_else(|| {
        AssetError::InvalidAccessor(format!("bufferView {view_idx} out of bounds"))
    })?;
    let buf = buffers
        .get(view.buffer)
        .ok_or(AssetError::MissingBuffer(view.buffer))?;
    let end = view
        .byte_offset
        .checked_add(view.byte_length)
        .ok_or_else(|| AssetError::InvalidAccessor(String::from("bufferView offset overflow")))?;
    let slice = buf.get(view.byte_offset..end).ok_or_else(|| {
        AssetError::InvalidAccessor(format!(
            "bufferView {view_idx} ({}..{end}) exceeds buffer {} len {}",
            view.byte_offset,
            view.buffer,
            buf.len()
        ))
    })?;
    Ok((slice, view.byte_stride))
}

fn decode_component_f32(
    bytes: &[u8],
    component_type: u32,
    normalized: bool,
) -> Result<f32, AssetError> {
    match component_type {
        COMPONENT_F32 => {
            let s = bytes.get(0..4).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated f32 component"))
            })?;
            Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        COMPONENT_I8 => {
            let v = *bytes
                .first()
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated i8")))?
                as i8;
            Ok(if normalized {
                (f32::from(v) / 127.0).max(-1.0)
            } else {
                f32::from(v)
            })
        }
        COMPONENT_U8 => {
            let v = *bytes
                .first()
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u8")))?;
            Ok(if normalized {
                f32::from(v) / 255.0
            } else {
                f32::from(v)
            })
        }
        COMPONENT_I16 => {
            let s = bytes.get(0..2).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated i16 component"))
            })?;
            let v = i16::from_le_bytes([s[0], s[1]]);
            Ok(if normalized {
                (f32::from(v) / 32767.0).max(-1.0)
            } else {
                f32::from(v)
            })
        }
        COMPONENT_U16 => {
            let s = bytes.get(0..2).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated u16 component"))
            })?;
            let v = u16::from_le_bytes([s[0], s[1]]);
            Ok(if normalized {
                f32::from(v) / 65535.0
            } else {
                f32::from(v)
            })
        }
        COMPONENT_U32 => {
            let s = bytes.get(0..4).ok_or_else(|| {
                AssetError::InvalidAccessor(String::from("truncated u32 component"))
            })?;
            let v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            Ok(if normalized {
                (f64::from(v) / 4_294_967_295.0) as f32
            } else {
                v as f32
            })
        }
        other => Err(AssetError::InvalidAccessor(format!(
            "unsupported componentType {other}"
        ))),
    }
}

fn decode_component_u32(bytes: &[u8], component_type: u32) -> Result<u32, AssetError> {
    match component_type {
        COMPONENT_U8 => bytes
            .first()
            .copied()
            .map(u32::from)
            .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u8 index"))),
        COMPONENT_U16 => {
            let s = bytes
                .get(0..2)
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u16 index")))?;
            Ok(u32::from(u16::from_le_bytes([s[0], s[1]])))
        }
        COMPONENT_U32 => {
            let s = bytes
                .get(0..4)
                .ok_or_else(|| AssetError::InvalidAccessor(String::from("truncated u32 index")))?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        other => Err(AssetError::InvalidAccessor(format!(
            "invalid integer componentType {other}"
        ))),
    }
}

fn accessor_layout(
    acc: AccessorDef,
    view_len: usize,
    view_stride: Option<usize>,
) -> Result<(usize, usize, usize), AssetError> {
    let comp_bytes = component_byte_size(acc.component_type)?;
    // Per glTF 2.0 §3.6.2.4, MAT2 and MAT3 pad each column to 4-byte boundaries when 1- or 2-byte components are used.
    let elem_bytes = match (acc.kind, comp_bytes) {
        (AccessorKind::Mat2, 1) => 8,
        (AccessorKind::Mat3, 1) => 12,
        (AccessorKind::Mat3, 2) => 24,
        _ => acc.kind.components() * comp_bytes,
    };
    let stride = view_stride.unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return Err(AssetError::InvalidAccessor(format!(
            "byteStride {stride} smaller than element size {elem_bytes}"
        )));
    }
    if acc.count > 0 {
        let span = (acc.count - 1)
            .checked_mul(stride)
            .and_then(|s| s.checked_add(elem_bytes))
            .and_then(|s| acc.byte_offset.checked_add(s))
            .ok_or_else(|| AssetError::InvalidAccessor(String::from("accessor span overflow")))?;
        if span > view_len {
            return Err(AssetError::InvalidAccessor(format!(
                "accessor span {span} exceeds bufferView length {view_len}"
            )));
        }
    }
    Ok((comp_bytes, elem_bytes, stride))
}

pub(super) fn read_accessor_floats(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
    expected_kind: Option<AccessorKind>,
) -> Result<(AccessorDef, Vec<f32>), AssetError> {
    let acc = *accessors
        .get(acc_idx)
        .ok_or_else(|| AssetError::InvalidAccessor(format!("accessor {acc_idx} out of bounds")))?;
    if let Some(expected) = expected_kind
        && acc.kind != expected
    {
        return Err(AssetError::InvalidAccessor(format!(
            "accessor {acc_idx} kind mismatch"
        )));
    }
    let comps = acc.kind.components();
    let total = acc
        .count
        .checked_mul(comps)
        .ok_or_else(|| AssetError::InvalidAccessor(String::from("accessor count overflow")))?;
    let Some(view_idx) = acc.buffer_view else {
        return Ok((acc, vec![0.0; total]));
    };

    let (slice, view_stride) = buffer_view_slice(buffers, views, view_idx)?;
    let (comp_bytes, _elem_bytes, stride) = accessor_layout(acc, slice.len(), view_stride)?;
    let mut out = Vec::with_capacity(total);

    for i in 0..acc.count {
        let elem_base = acc.byte_offset + i * stride;
        match (acc.kind, comp_bytes) {
            (AccessorKind::Mat2, 1) => {
                for col in 0..2 {
                    for row in 0..2 {
                        let off = elem_base + col * 4 + row;
                        out.push(decode_component_f32(
                            &slice[off..],
                            acc.component_type,
                            acc.normalized,
                        )?);
                    }
                }
            }
            (AccessorKind::Mat3, 1 | 2) => {
                let col_stride = if comp_bytes == 1 { 4 } else { 8 };
                for col in 0..3 {
                    for row in 0..3 {
                        let off = elem_base + col * col_stride + row * comp_bytes;
                        out.push(decode_component_f32(
                            &slice[off..],
                            acc.component_type,
                            acc.normalized,
                        )?);
                    }
                }
            }
            _ => {
                for c in 0..comps {
                    let off = elem_base + c * comp_bytes;
                    out.push(decode_component_f32(
                        &slice[off..],
                        acc.component_type,
                        acc.normalized,
                    )?);
                }
            }
        }
    }
    Ok((acc, out))
}

pub(super) fn read_accessor_vec2(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[f32; 2]>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Vec2))?;
    Ok(raw.as_chunks::<2>().0.to_vec())
}

pub(super) fn read_accessor_vec3(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[f32; 3]>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Vec3))?;
    Ok(raw.as_chunks::<3>().0.to_vec())
}

pub(super) fn read_accessor_vec4(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[f32; 4]>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Vec4))?;
    Ok(raw.as_chunks::<4>().0.to_vec())
}

pub(super) fn read_accessor_mat4(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<Mat4>, AssetError> {
    let (_, raw) =
        read_accessor_floats(buffers, views, accessors, acc_idx, Some(AccessorKind::Mat4))?;
    Ok(raw
        .as_chunks::<16>()
        .0
        .iter()
        .map(Mat4::from_cols_array)
        .collect())
}

pub(super) fn read_accessor_indices(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<u32>, AssetError> {
    let acc = *accessors.get(acc_idx).ok_or_else(|| {
        AssetError::InvalidAccessor(format!("index accessor {acc_idx} out of bounds"))
    })?;
    if acc.kind != AccessorKind::Scalar {
        return Err(AssetError::InvalidAccessor(format!(
            "index accessor {acc_idx} must be SCALAR"
        )));
    }
    let Some(view_idx) = acc.buffer_view else {
        return Ok(vec![0; acc.count]);
    };
    let (slice, view_stride) = buffer_view_slice(buffers, views, view_idx)?;
    let (_comp_bytes, _elem_bytes, stride) = accessor_layout(acc, slice.len(), view_stride)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = acc.byte_offset + i * stride;
        out.push(decode_component_u32(&slice[off..], acc.component_type)?);
    }
    Ok(out)
}

pub(super) fn read_accessor_joints(
    buffers: &[Cow<'_, [u8]>],
    views: &[BufferViewDef],
    accessors: &[AccessorDef],
    acc_idx: usize,
) -> Result<Vec<[u16; 4]>, AssetError> {
    let acc = *accessors.get(acc_idx).ok_or_else(|| {
        AssetError::InvalidAccessor(format!("JOINTS_0 accessor {acc_idx} out of bounds"))
    })?;
    if acc.kind != AccessorKind::Vec4 {
        return Err(AssetError::InvalidAccessor(format!(
            "JOINTS_0 accessor {acc_idx} must be VEC4"
        )));
    }
    if !matches!(acc.component_type, COMPONENT_U8 | COMPONENT_U16) {
        return Err(AssetError::InvalidAccessor(format!(
            "JOINTS_0 accessor {acc_idx} must use u8 (5121) or u16 (5123)"
        )));
    }
    let Some(view_idx) = acc.buffer_view else {
        return Ok(vec![[0; 4]; acc.count]);
    };
    let (slice, view_stride) = buffer_view_slice(buffers, views, view_idx)?;
    let (comp_bytes, _elem_bytes, stride) = accessor_layout(acc, slice.len(), view_stride)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let base = acc.byte_offset + i * stride;
        let mut joints = [0u16; 4];
        for (c, slot) in joints.iter_mut().enumerate() {
            let v = decode_component_u32(&slice[base + c * comp_bytes..], acc.component_type)?;
            *slot = u16::try_from(v).unwrap_or(u16::MAX);
        }
        out.push(joints);
    }
    Ok(out)
}

#[inline]
pub(super) fn normalize_skin_weights(w: [f32; 4]) -> [f32; 4] {
    let clamped = [w[0].max(0.0), w[1].max(0.0), w[2].max(0.0), w[3].max(0.0)];
    let sum = clamped[0] + clamped[1] + clamped[2] + clamped[3];
    if sum > 1e-8 {
        [
            clamped[0] / sum,
            clamped[1] / sum,
            clamped[2] / sum,
            clamped[3] / sum,
        ]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

pub(super) fn map_gltf_wrap(code: u32) -> TextureWrap {
    match code {
        33071 => TextureWrap::ClampToEdge,
        33648 => TextureWrap::MirrorRepeat,
        _ => TextureWrap::Repeat,
    }
}

pub(super) fn map_gltf_filter(mag: Option<u32>, min: Option<u32>) -> TextureFilter {
    match mag.or(min) {
        Some(9728 | 9984 | 9986) => TextureFilter::Nearest,
        _ => TextureFilter::Linear,
    }
}

pub(super) fn infer_mime_from_uri(uri: &str) -> Option<String> {
    let lower = uri.to_ascii_lowercase();
    if lower.ends_with(".png") {
        Some(String::from("image/png"))
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        Some(String::from("image/jpeg"))
    } else if lower.ends_with(".bmp") {
        Some(String::from("image/bmp"))
    } else if lower.ends_with(".tga") {
        Some(String::from("image/tga"))
    } else if lower.ends_with(".rgba") {
        Some(String::from("image/x-rgba8"))
    } else {
        None
    }
}

pub(super) fn compute_smooth_normals(positions: &[[f32; 3]], tri_indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for tri in tri_indices.as_chunks::<3>().0 {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            positions.get(tri[0] as usize),
            positions.get(tri[1] as usize),
            positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let a = Vec3::from_array(p0);
        let b = Vec3::from_array(p1);
        let c = Vec3::from_array(p2);
        let area_normal = (b - a).cross(c - a);
        acc[tri[0] as usize] += area_normal;
        acc[tri[1] as usize] += area_normal;
        acc[tri[2] as usize] += area_normal;
    }
    acc.into_iter()
        .map(|n| n.normalize_or(Vec3::Y).to_array())
        .collect()
}

pub(super) fn topology_to_triangle_list(
    mode: u32,
    raw_indices: Vec<u32>,
) -> Result<Vec<u32>, AssetError> {
    match mode {
        4 => {
            if !raw_indices.len().is_multiple_of(3) {
                return Err(AssetError::InvalidAccessor(format!(
                    "TRIANGLES index count {} is not a multiple of 3",
                    raw_indices.len()
                )));
            }
            Ok(raw_indices)
        }
        5 => {
            if raw_indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut tris = Vec::with_capacity((raw_indices.len() - 2) * 3);
            for i in 0..(raw_indices.len() - 2) {
                let (a, b, c) = if i & 1 == 0 {
                    (raw_indices[i], raw_indices[i + 1], raw_indices[i + 2])
                } else {
                    (raw_indices[i + 1], raw_indices[i], raw_indices[i + 2])
                };
                tris.extend_from_slice(&[a, b, c]);
            }
            Ok(tris)
        }
        6 => {
            if raw_indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut tris = Vec::with_capacity((raw_indices.len() - 2) * 3);
            let v0 = raw_indices[0];
            for i in 1..(raw_indices.len() - 1) {
                tris.extend_from_slice(&[v0, raw_indices[i], raw_indices[i + 1]]);
            }
            Ok(tris)
        }
        other => Err(AssetError::InvalidAccessor(format!(
            "unsupported glTF primitive topology mode {other}"
        ))),
    }
}
