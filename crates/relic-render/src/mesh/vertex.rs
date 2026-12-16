//! Compressed 20-byte GPU mesh vertex format (`Snorm16x2` octahedral normals + `Float16x2` UVs).
//!
//! Compresses per-vertex mesh geometry from `32 B` (`pos: [f32; 3]`, `normal: [f32; 3]`,
//! `uv: [f32; 2]`) to `20 B` (`-37.5%` vertex fetch bandwidth) using only core WebGPU vertex
//! formats (`Float32x3`, `Snorm16x2`, `Float16x2`) — requires `wgpu::Features::empty()` and no
//! `shader-f16` shader extension.

use bytemuck::{Pod, Zeroable};
use relic_core::Vertex;

/// Maximum finite magnitude representable in IEEE-754 binary16 (`65504.0`).
pub const F16_MAX: f32 = 65_504.0;

/// Compressed 20-byte GPU mesh vertex (`37.5%` smaller than uncompressed `32 B` `f32` vertices):
///
/// * `@location(0)` `Float32x3` (`12 B`, offset `0`): object-space position
/// * `@location(1)` `Snorm16x2` (`4 B`, offset `12`): octahedral-encoded unit normal
/// * `@location(2)` `Float16x2` (`4 B`, offset `16`): IEEE-754 half-float texture UV
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuVertex {
    pub(crate) pos: [f32; 3],
    pub(crate) normal_oct: [i16; 2],
    pub(crate) uv_f16: [u16; 2],
}

impl GpuVertex {
    /// Packs a CPU [`Vertex`] into the compressed 20-byte GPU layout.
    #[inline]
    pub(crate) fn from_mesh_vertex(v: &Vertex) -> Self {
        Self {
            pos: v.pos,
            normal_oct: encode_oct_snorm16(v.normal),
            uv_f16: [encode_uv_f16(v.uv[0]), encode_uv_f16(v.uv[1])],
        }
    }
}

/// Vertex attribute descriptors matching [`GpuVertex`]'s 20-byte packed layout.
pub(crate) const VERTEX_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm16x2, 2 => Float16x2];

/// Encodes a 3D normal into a pair of `Snorm16` octahedral coordinates (`[-32767, 32767]`).
///
/// Non-unit inputs are normalized before projection; degenerate zero or non-finite normals fall
/// back to `+Y` (`[0.0, 1.0, 0.0]`). Round-trip angular error against [`decode_oct_snorm16`] (and
/// the matching WGSL `decode_oct_normal`) is `< 0.0003 rad` across the entire unit sphere.
#[inline]
pub fn encode_oct_snorm16(normal: [f32; 3]) -> [i16; 2] {
    let [mut x, mut y, mut z] = normal;
    let len_sq = x * x + y * y + z * z;
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        x = 0.0;
        y = 1.0;
        z = 0.0;
    } else {
        let inv_len = len_sq.sqrt().recip();
        x *= inv_len;
        y *= inv_len;
        z *= inv_len;
    }

    let inv_l1 = (x.abs() + y.abs() + z.abs()).recip();
    let ox = x * inv_l1;
    let oy = y * inv_l1;
    let (oct_x, oct_y) = if z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - oy.abs()) * sx, (1.0 - ox.abs()) * sy)
    } else {
        (ox, oy)
    };

    [
        (oct_x.clamp(-1.0, 1.0) * 32_767.0).round() as i16,
        (oct_y.clamp(-1.0, 1.0) * 32_767.0).round() as i16,
    ]
}

/// Decodes a `Snorm16x2` octahedral normal back to a unit 3D vector using the exact same formula
/// as WGSL `decode_oct_normal`.
#[inline]
pub fn decode_oct_snorm16(oct: [i16; 2]) -> [f32; 3] {
    let ex = (f32::from(oct[0]) / 32_767.0).max(-1.0);
    let ey = (f32::from(oct[1]) / 32_767.0).max(-1.0);
    let mut nx = ex;
    let mut ny = ey;
    let nz = 1.0 - ex.abs() - ey.abs();
    let t = (-nz).max(0.0);
    nx += if nx >= 0.0 { -t } else { t };
    ny += if ny >= 0.0 { -t } else { t };
    let inv_len = (nx * nx + ny * ny + nz * nz).sqrt().recip();
    [nx * inv_len, ny * inv_len, nz * inv_len]
}

/// Encodes an `f32` into IEEE-754 binary16 (`u16` bit pattern) using round-to-nearest-even.
///
/// Handles normals, subnormals, signed zero, infinities, and quiet NaNs deterministically with
/// zero external dependencies.
#[inline]
pub fn encode_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00 // quiet NaN
        } else {
            sign | 0x7c00 // infinity
        };
    }

    if exp > 112 {
        // Normal binary16 range (unbiased exponent >= -14).
        let h_exp = (exp - 112) as u32;
        let round_bit = 0x1000_u32;
        let sticky = mant & 0x0fff;
        let q = mant >> 13;
        let lsb = q & 1;
        let rounded = q + u32::from((mant & round_bit) != 0 && (sticky != 0 || lsb != 0));
        let combined = (h_exp << 10) + rounded;
        if combined >= 0x7c00 {
            return sign | 0x7c00;
        }
        return sign | (combined as u16);
    }

    if exp >= 102 {
        // Subnormal binary16 range (unbiased exponent -25..=-15).
        let m = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let round_bit = 1_u32 << (shift - 1);
        let sticky = m & (round_bit - 1);
        let q = m >> shift;
        let lsb = q & 1;
        let rounded = q + u32::from((m & round_bit) != 0 && (sticky != 0 || lsb != 0));
        return sign | (rounded as u16);
    }

    // Underflow to signed zero.
    sign
}

/// Decodes an IEEE-754 binary16 `u16` bit pattern back to `f32`.
#[inline]
pub fn decode_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize leading 1.
        let mut m = mant;
        let mut e = 127_i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }

    if exp == 31 {
        let f_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }

    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Encodes a mesh UV coordinate into binary16, clamping finite values to `[-F16_MAX, F16_MAX]`
/// and mapping non-finite values to `0.0` so UV fetches never produce NaN/Inf.
#[inline]
fn encode_uv_f16(v: f32) -> u16 {
    if !v.is_finite() {
        return 0;
    }
    encode_f16(v.clamp(-F16_MAX, F16_MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_vertex_layout_is_20_bytes_and_matches_attrs() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 20);
        assert_eq!(std::mem::align_of::<GpuVertex>(), 4);
        assert_eq!(std::mem::offset_of!(GpuVertex, pos), 0);
        assert_eq!(std::mem::offset_of!(GpuVertex, normal_oct), 12);
        assert_eq!(std::mem::offset_of!(GpuVertex, uv_f16), 16);

        assert_eq!(VERTEX_ATTRS[0].offset, 0);
        assert_eq!(VERTEX_ATTRS[0].format, wgpu::VertexFormat::Float32x3);
        assert_eq!(VERTEX_ATTRS[0].shader_location, 0);

        assert_eq!(VERTEX_ATTRS[1].offset, 12);
        assert_eq!(VERTEX_ATTRS[1].format, wgpu::VertexFormat::Snorm16x2);
        assert_eq!(VERTEX_ATTRS[1].shader_location, 1);

        assert_eq!(VERTEX_ATTRS[2].offset, 16);
        assert_eq!(VERTEX_ATTRS[2].format, wgpu::VertexFormat::Float16x2);
        assert_eq!(VERTEX_ATTRS[2].shader_location, 2);
    }

    #[test]
    fn octahedral_normal_roundtrip_accuracy_under_0_0003_rad() {
        // Test cardinal axes, diagonals, and a dense Fibonacci sphere (4096 directions).
        let mut max_err = 0.0_f32;
        let special: [[f32; 3]; 11] = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, 0.0],
            [-1.0, 0.0, -1.0],
            [0.0, -1.0, -1.0],
        ];
        let angular_err = |a: [f32; 3], b: [f32; 3]| -> f32 {
            let dx = f64::from(a[0]) - f64::from(b[0]);
            let dy = f64::from(a[1]) - f64::from(b[1]);
            let dz = f64::from(a[2]) - f64::from(b[2]);
            let chord = (dx * dx + dy * dy + dz * dz).sqrt();
            (2.0 * (0.5 * chord).min(1.0).asin()) as f32
        };
        for n in special {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let unit = [n[0] / len, n[1] / len, n[2] / len];
            let dec = decode_oct_snorm16(encode_oct_snorm16(unit));
            max_err = max_err.max(angular_err(unit, dec));
        }

        let count = 4096_usize;
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..count {
            let y = 1.0 - (2.0 * i as f32 + 1.0) / count as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            let unit = [theta.cos() * r, y, theta.sin() * r];
            let dec = decode_oct_snorm16(encode_oct_snorm16(unit));
            max_err = max_err.max(angular_err(unit, dec));
        }

        assert!(
            max_err < 0.0003,
            "octahedral normal max angular error {max_err} rad exceeded 0.0003 rad"
        );

        // Degenerate zero normal falls back to +Y.
        let fallback = decode_oct_snorm16(encode_oct_snorm16([0.0, 0.0, 0.0]));
        assert!((fallback[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn encode_f16_exact_across_range_and_special_values() {
        assert_eq!(encode_f16(0.0), 0x0000);
        assert_eq!(encode_f16(-0.0), 0x8000);
        assert_eq!(encode_f16(1.0), 0x3c00);
        assert_eq!(encode_f16(-1.0), 0xbc00);
        assert_eq!(encode_f16(0.5), 0x3800);
        assert_eq!(encode_f16(2.0), 0x4000);
        assert_eq!(encode_f16(F16_MAX), 0x7bff);
        assert_eq!(encode_f16(-F16_MAX), 0xfbff);
        assert_eq!(encode_f16(f32::INFINITY), 0x7c00);
        assert_eq!(encode_f16(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(encode_f16(f32::NAN) & 0x7fff, 0x7e00);

        // Exact round-trip for every finite f16 bit pattern.
        for bits in 0_u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1f;
            if exp == 31 {
                continue;
            }
            let f = decode_f16(bits);
            assert_eq!(
                encode_f16(f),
                bits,
                "f16 round-trip failed for 0x{bits:04x} ({f})"
            );
        }

        // Common UV values stay accurate across [-65504, 65504].
        for &v in &[
            -65_504.0_f32,
            -1024.0,
            -16.5,
            -1.0,
            -0.25,
            0.0,
            0.125,
            0.333_333_34,
            0.5,
            0.75,
            1.0,
            4.25,
            256.0,
            65_504.0,
        ] {
            let decoded = decode_f16(encode_f16(v));
            let tol = (v.abs() * 1e-3).max(1e-4);
            assert!(
                (decoded - v).abs() <= tol,
                "f16 error too large for {v}: got {decoded}"
            );
        }
    }
}
