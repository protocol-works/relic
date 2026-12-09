//! Compact `.rgv` (`b"RGV1"`) binary container, 2D zig-zag frequency ordering, and zero-run RLE
//! entropy coding for [`super::GeometryVideo`].

use glam::Vec3;

use crate::raycast::Aabb;

use super::{GeometryVideoConfig, GeometryVideoError, MAX_FRAMES, MAX_GRID_DIM};

pub(super) const RGV_MAGIC: [u8; 4] = *b"RGV1";
pub(super) const RGV_VERSION: u8 = 1;
pub(super) const RGV_HEADER_BYTES: usize = 54;

const FLAG_LOOPING: u8 = 0x01;
const KNOWN_FLAGS_MASK: u8 = FLAG_LOOPING;

const TAG_EOB: u8 = 0x00;
const TAG_SHORT_ZERO_MAX: u8 = 0x3F;
const TAG_LONG_ZERO: u8 = 0x40;
const TAG_FULL_I16: u8 = 0x41;
const TAG_SMALL_NONZERO_BASE: u8 = 0x80;

pub(super) struct ParsedHeader {
    pub(super) cols: u32,
    pub(super) rows: u32,
    pub(super) frame_count: usize,
    pub(super) config: GeometryVideoConfig,
    pub(super) bounds: Aabb,
}

/// Computes the 2D anti-diagonal zig-zag traversal order of a `cols × rows` DCT block so
/// low-frequency `(u + v)` modes appear first and high-frequency zero tails collapse into a
/// single `TAG_EOB` byte.
pub(super) fn build_zigzag_order(cols: u32, rows: u32) -> Vec<usize> {
    let w = cols as usize;
    let h = rows as usize;
    let mut order = Vec::with_capacity(w * h);
    if w == 0 || h == 0 {
        return order;
    }
    let max_diag = (w - 1) + (h - 1);
    for d in 0..=max_diag {
        let r_min = d.saturating_sub(w - 1);
        let r_max = d.min(h - 1);
        if d & 1 == 0 {
            for r in (r_min..=r_max).rev() {
                let c = d - r;
                order.push(r * w + c);
            }
        } else {
            for r in r_min..=r_max {
                let c = d - r;
                order.push(r * w + c);
            }
        }
    }
    order
}

pub(super) fn write_header(
    out: &mut Vec<u8>,
    cols: u32,
    rows: u32,
    frame_count: u32,
    config: &GeometryVideoConfig,
    bounds: &Aabb,
) {
    out.extend_from_slice(&RGV_MAGIC);
    out.push(RGV_VERSION);
    let flags = if config.looping { FLAG_LOOPING } else { 0 };
    out.push(flags);
    out.extend_from_slice(&(cols as u16).to_le_bytes());
    out.extend_from_slice(&(rows as u16).to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    out.extend_from_slice(&config.fps.to_le_bytes());
    out.extend_from_slice(&config.keyframe_interval.to_le_bytes());
    out.extend_from_slice(&config.quant_step_iframe.to_le_bytes());
    out.extend_from_slice(&config.quant_step_pframe.to_le_bytes());
    for axis in 0..3 {
        out.extend_from_slice(&bounds.min[axis].to_le_bytes());
    }
    for axis in 0..3 {
        out.extend_from_slice(&bounds.max[axis].to_le_bytes());
    }
}

pub(super) fn read_header(bytes: &[u8]) -> Result<(ParsedHeader, usize), GeometryVideoError> {
    if bytes.len() < 4 {
        return Err(GeometryVideoError::UnexpectedEof);
    }
    if bytes[0..4] != RGV_MAGIC {
        return Err(GeometryVideoError::InvalidMagic);
    }
    if bytes.len() < RGV_HEADER_BYTES {
        return Err(GeometryVideoError::UnexpectedEof);
    }
    let version = bytes[4];
    if version != RGV_VERSION {
        return Err(GeometryVideoError::UnsupportedVersion(version));
    }
    let flags = bytes[5];
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(GeometryVideoError::CorruptStream(
            "unknown RGV1 header flag",
        ));
    }
    let looping = (flags & FLAG_LOOPING) != 0;

    let cols = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let rows = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    if cols < 2 || rows < 2 || cols > MAX_GRID_DIM || rows > MAX_GRID_DIM {
        return Err(GeometryVideoError::InvalidGrid { cols, rows });
    }

    let frame_count_u32 = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
    if frame_count_u32 == 0 {
        return Err(GeometryVideoError::EmptyFrames);
    }
    if frame_count_u32 > MAX_FRAMES {
        return Err(GeometryVideoError::CorruptStream(
            "frame count exceeds maximum limit",
        ));
    }
    let frame_count = frame_count_u32 as usize;
    // Each encoded frame requires at least 1 frame-kind byte + 3 channel EOB bytes = 4 bytes.
    let payload_bytes = bytes.len() - RGV_HEADER_BYTES;
    if frame_count.saturating_mul(4) > payload_bytes {
        return Err(GeometryVideoError::UnexpectedEof);
    }

    let fps = read_f32(&bytes[14..18]);
    let keyframe_interval = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let quant_step_iframe = read_f32(&bytes[22..26]);
    let quant_step_pframe = read_f32(&bytes[26..30]);
    if !fps.is_finite()
        || fps <= 0.0
        || keyframe_interval == 0
        || !quant_step_iframe.is_finite()
        || quant_step_iframe <= 0.0
        || quant_step_iframe > 1.0
        || !quant_step_pframe.is_finite()
        || quant_step_pframe <= 0.0
        || quant_step_pframe > 1.0
    {
        return Err(GeometryVideoError::CorruptStream(
            "invalid RGV1 rate or quantization header parameter",
        ));
    }

    let min = Vec3::new(
        read_f32(&bytes[30..34]),
        read_f32(&bytes[34..38]),
        read_f32(&bytes[38..42]),
    );
    let max = Vec3::new(
        read_f32(&bytes[42..46]),
        read_f32(&bytes[46..50]),
        read_f32(&bytes[50..54]),
    );
    if !min.is_finite() || !max.is_finite() || !max.cmpgt(min).all() {
        return Err(GeometryVideoError::CorruptStream(
            "invalid or degenerate RGV1 bounding box",
        ));
    }

    let config = GeometryVideoConfig {
        fps,
        keyframe_interval,
        quant_step_iframe,
        quant_step_pframe,
        looping,
    };
    Ok((
        ParsedHeader {
            cols,
            rows,
            frame_count,
            config,
            bounds: Aabb { min, max },
        },
        RGV_HEADER_BYTES,
    ))
}

/// Encodes one zig-zag-ordered quantized `i16` coefficient plane into `out`.
pub(super) fn encode_rle_plane(zz_coeffs: &[i16], out: &mut Vec<u8>) {
    let mut last_nonzero_end = zz_coeffs.len();
    while last_nonzero_end > 0 && zz_coeffs[last_nonzero_end - 1] == 0 {
        last_nonzero_end -= 1;
    }

    let mut idx = 0;
    while idx < last_nonzero_end {
        let v = zz_coeffs[idx];
        if v == 0 {
            let start = idx;
            while idx < last_nonzero_end && zz_coeffs[idx] == 0 {
                idx += 1;
            }
            let mut run = idx - start;
            while run > usize::from(u16::MAX) {
                out.push(TAG_LONG_ZERO);
                out.extend_from_slice(&u16::MAX.to_le_bytes());
                run -= usize::from(u16::MAX);
            }
            if run > usize::from(TAG_SHORT_ZERO_MAX) {
                out.push(TAG_LONG_ZERO);
                out.extend_from_slice(&(run as u16).to_le_bytes());
            } else if run > 0 {
                out.push(run as u8);
            }
        } else {
            if (-64..=-1).contains(&v) {
                let code = (v + 64) as u8;
                out.push(TAG_SMALL_NONZERO_BASE + code);
            } else if (1..=64).contains(&v) {
                let code = (v + 63) as u8;
                out.push(TAG_SMALL_NONZERO_BASE + code);
            } else {
                out.push(TAG_FULL_I16);
                out.extend_from_slice(&v.to_le_bytes());
            }
            idx += 1;
        }
    }

    if last_nonzero_end < zz_coeffs.len() {
        out.push(TAG_EOB);
    }
}

/// Decodes one zig-zag-ordered quantized `i16` coefficient plane into `dst_grid` (indexed via
/// `zigzag`), returning the updated byte cursor.
pub(super) fn decode_rle_plane(
    bytes: &[u8],
    mut cursor: usize,
    zigzag: &[usize],
    dst_grid: &mut [i16],
) -> Result<usize, GeometryVideoError> {
    dst_grid.fill(0);
    let n = zigzag.len();
    let mut k = 0_usize;

    while k < n {
        let Some(&tag) = bytes.get(cursor) else {
            return Err(GeometryVideoError::UnexpectedEof);
        };
        cursor += 1;

        if tag == TAG_EOB {
            break;
        } else if tag <= TAG_SHORT_ZERO_MAX {
            let run = usize::from(tag);
            if k + run > n {
                return Err(GeometryVideoError::CorruptStream(
                    "RLE short zero-run overflows DCT block",
                ));
            }
            k += run;
        } else if tag == TAG_LONG_ZERO {
            let Some(raw) = bytes.get(cursor..cursor + 2) else {
                return Err(GeometryVideoError::UnexpectedEof);
            };
            cursor += 2;
            let run = usize::from(u16::from_le_bytes([raw[0], raw[1]]));
            if run == 0 || k + run > n {
                return Err(GeometryVideoError::CorruptStream(
                    "RLE long zero-run is zero or overflows DCT block",
                ));
            }
            k += run;
        } else if tag == TAG_FULL_I16 {
            let Some(raw) = bytes.get(cursor..cursor + 2) else {
                return Err(GeometryVideoError::UnexpectedEof);
            };
            cursor += 2;
            let val = i16::from_le_bytes([raw[0], raw[1]]);
            if val == 0 {
                return Err(GeometryVideoError::CorruptStream(
                    "non-canonical zero value encoded with TAG_FULL_I16",
                ));
            }
            dst_grid[zigzag[k]] = val;
            k += 1;
        } else if tag >= TAG_SMALL_NONZERO_BASE {
            let code = i16::from(tag - TAG_SMALL_NONZERO_BASE);
            let val = if code < 64 { code - 64 } else { code - 63 };
            dst_grid[zigzag[k]] = val;
            k += 1;
        } else {
            return Err(GeometryVideoError::CorruptStream("unknown RGV1 RLE opcode"));
        }
    }

    Ok(cursor)
}

#[inline]
fn read_f32(slice: &[u8]) -> f32 {
    f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
}
