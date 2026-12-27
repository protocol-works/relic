//! Packing [`GaussianSplatCloud`] attributes into the compact `Rgba32Uint` data texture.

use relic_core::GaussianSplatCloud;

/// Texels of the compact `Rgba32Uint` data texture one splat occupies (32 bytes/splat).
pub(super) const TEXELS_PER_SPLAT: u32 = 2;
/// Widest data texture used; clouds that need more texels grow in height instead.
pub(super) const MAX_DATA_WIDTH: u32 = 4096;

/// Size of the data texture for `count` splats, or `None` when they do not fit.
pub(super) fn data_extent(count: usize, max_dimension: u32) -> Option<(u32, u32)> {
    let limit = max_dimension.min(MAX_DATA_WIDTH) & !(TEXELS_PER_SPLAT - 1);
    if limit == 0 {
        return None;
    }
    let texels = count.max(1) as u64 * u64::from(TEXELS_PER_SPLAT);
    // Roughly square, and a multiple of two wide so no splat straddles two rows.
    let side = (texels as f64).sqrt().ceil() as u32;
    let width = side.next_power_of_two().max(TEXELS_PER_SPLAT).min(limit);
    let height = texels.div_ceil(u64::from(width));
    (height <= u64::from(max_dimension)).then_some((width, height as u32))
}

/// Most splats one mesh can hold when textures are limited to `max_dimension` texels a side.
pub(super) fn capacity_for(max_dimension: u32) -> usize {
    let width = max_dimension.min(MAX_DATA_WIDTH) & !(TEXELS_PER_SPLAT - 1);
    (u64::from(width) * u64::from(max_dimension) / u64::from(TEXELS_PER_SPLAT)) as usize
}

/// Packs two `f32` values into one `u32` as IEEE-754 `f16` (low 16 bits = `a`, high 16 bits = `b`),
/// matching WGSL `unpack2x16float`.
#[inline]
fn pack_f16x2(a: f32, b: f32) -> u32 {
    let lo = u32::from(crate::encode_f16(a));
    let hi = u32::from(crate::encode_f16(b));
    lo | (hi << 16)
}

/// Packs a non-negative HDR RGB color into unsigned shared-exponent `RGB9E5` (9-bit mantissa per
/// channel, 5-bit shared exponent, range `[0, 65408]`).
#[inline]
fn pack_rgb9e5(rgb: [f32; 3]) -> u32 {
    const MAX_RGB9E5: f32 = 65_408.0;
    let r = rgb[0].clamp(0.0, MAX_RGB9E5);
    let g = rgb[1].clamp(0.0, MAX_RGB9E5);
    let b = rgb[2].clamp(0.0, MAX_RGB9E5);
    let max_c = r.max(g).max(b);
    if max_c < 1.525_878_9e-5 {
        return 0;
    }
    let mut exp_shared = ((max_c.log2().floor() as i32) + 16).clamp(0, 31);
    let mut denom = 2.0_f32.powi(exp_shared - 24);
    if (max_c / denom).round() >= 512.0 && exp_shared < 31 {
        exp_shared += 1;
        denom *= 2.0;
    }
    let inv_denom = 1.0 / denom;
    let rm = ((r * inv_denom).round() as u32).min(511);
    let gm = ((g * inv_denom).round() as u32).min(511);
    let bm = ((b * inv_denom).round() as u32).min(511);
    rm | (gm << 9) | (bm << 18) | ((exp_shared as u32) << 27)
}

/// Packs `cloud` into `width × height` `Rgba32Uint` texels, two per splat (32 bytes/splat):
/// - Texel 0: `(bitcast<u32>(x), bitcast<u32>(y), bitcast<u32>(z), f16x2(max_scale, opacity))`
/// - Texel 1: `(f16x2(n_xx, n_xy), f16x2(n_xz, n_yy), f16x2(n_yz, n_zz), rgb9e5(r, g, b))`
///
/// Covariance entries are normalized by `max_scale^2` (using the quantized `f16` `max_scale`) so
/// every entry lies in `[-1, 1]` with full `f16` mantissa precision across 10+ orders of magnitude.
/// Splats with non-finite values are stored as all-zero texels so they are never drawn.
pub(super) fn pack_splats(cloud: &GaussianSplatCloud, width: u32, height: u32) -> Vec<u32> {
    let mut texels = vec![0u32; width as usize * height as usize * 4];
    for (splat, out) in cloud.splats.iter().zip(texels.as_chunks_mut::<8>().0) {
        let cov = splat.covariance();
        let raw_scale = splat.scale.abs().max_element();
        let opacity = splat.opacity.clamp(0.0, 1.0);
        let finite = splat.position.is_finite()
            && raw_scale.is_finite()
            && splat.opacity.is_finite()
            && cov.is_finite()
            && splat.color.iter().all(|v| v.is_finite());
        if !finite {
            continue;
        }
        let s_quant = crate::decode_f16(crate::encode_f16(raw_scale.min(65_504.0)));
        let inv_s2 = if s_quant > 0.0 {
            1.0 / (s_quant * s_quant)
        } else {
            0.0
        };
        *out = [
            splat.position.x.to_bits(),
            splat.position.y.to_bits(),
            splat.position.z.to_bits(),
            pack_f16x2(s_quant, opacity),
            pack_f16x2(cov.x_axis.x * inv_s2, cov.y_axis.x * inv_s2),
            pack_f16x2(cov.z_axis.x * inv_s2, cov.y_axis.y * inv_s2),
            pack_f16x2(cov.z_axis.y * inv_s2, cov.z_axis.z * inv_s2),
            pack_rgb9e5(splat.color),
        ];
    }
    texels
}
