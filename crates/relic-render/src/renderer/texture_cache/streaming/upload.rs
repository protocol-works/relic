//! Single-pass CPU mip extraction and deferred GPU mip-tier upload/promotion helpers for
//! [`super`].

use std::sync::OnceLock;

use glam::Vec3;
use relic_core::{Texture2D, TextureFilter, full_mip_level_count, mip_extent};

use super::StreamTexKind;
use crate::renderer::texture_cache::{PendingUpload, srgb_decode_table};
use crate::texture::{GpuTexture2D, GpuTextureDesc};

fn srgb_decode_u16_table() -> &'static [u16; 256] {
    static TABLE: OnceLock<[u16; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let f = srgb_decode_table();
        std::array::from_fn(|i| (f[i] * 65535.0).round() as u16)
    })
}

/// Extracts mip level `skip_levels` (`(dw, dh) = mip_extent(sw, sh, skip_levels)`) from tightly
/// packed base RGBA8 pixels in a single pass with one output allocation.
pub(super) fn extract_mip_level_rgba8(
    src: &[u8],
    (sw, sh): (u32, u32),
    skip_levels: u32,
    srgb: bool,
    normal_map: bool,
) -> Vec<u8> {
    if skip_levels == 0 {
        return src.to_vec();
    }
    let (dw, dh) = mip_extent(sw, sh, skip_levels);
    let (sw_u, sh_u, dw_u, dh_u) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let expected_src = sw_u.saturating_mul(sh_u).saturating_mul(4);
    if src.len() < expected_src || sw == 0 || sh == 0 {
        return vec![255_u8; dw_u * dh_u * 4];
    }

    // Fast exact integer block reducer for power-of-two halvings (`256, 512, 1024, 2048, 4096`).
    if skip_levels < 16 && (dw << skip_levels) == sw && (dh << skip_levels) == sh {
        return extract_pow2_rgba8(src, (sw_u, dw_u, dh_u), skip_levels, srgb, normal_map);
    }

    // General single-pass area-weighted box integration for non-power-of-two extents.
    extract_general_rgba8(src, (sw_u, sh_u), (dw_u, dh_u), srgb, normal_map)
}

fn extract_pow2_rgba8(
    src: &[u8],
    (sw_u, dw_u, dh_u): (usize, usize, usize),
    skip_levels: u32,
    srgb: bool,
    normal_map: bool,
) -> Vec<u8> {
    let block = 1_usize << skip_levels;
    let shift = 2 * skip_levels;
    let count = 1_u64 << shift;
    let half = count / 2;
    let mut out = Vec::with_capacity(dw_u * dh_u * 4);

    if normal_map {
        for dy in 0..dh_u {
            let y0 = dy << skip_levels;
            for dx in 0..dw_u {
                let x0 = dx << skip_levels;
                let (mut nx_sum, mut ny_sum, mut nz_sum) = (0_i64, 0_i64, 0_i64);
                let mut a_sum = 0_u64;
                for by in 0..block {
                    let row = &src[((y0 + by) * sw_u + x0) * 4..][..block * 4];
                    for px in row.as_chunks::<4>().0 {
                        nx_sum += i64::from(px[0]) * 2 - 255;
                        ny_sum += i64::from(px[1]) * 2 - 255;
                        nz_sum += i64::from(px[2]) * 2 - 255;
                        a_sum += u64::from(px[3]);
                    }
                }
                let sum_n = Vec3::new(nx_sum as f32, ny_sum as f32, nz_sum as f32);
                let len_sq = sum_n.length_squared();
                let unit = if len_sq > 1e-12 {
                    sum_n / len_sq.sqrt()
                } else {
                    Vec3::Z
                };
                out.push(((unit.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push(((unit.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push(((unit.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push(((a_sum + half) >> shift).min(255) as u8);
            }
        }
        return out;
    }

    if srgb {
        let lut = srgb_decode_u16_table();
        let inv_norm = 1.0 / ((count as f32) * 65535.0);
        for dy in 0..dh_u {
            let y0 = dy << skip_levels;
            for dx in 0..dw_u {
                let x0 = dx << skip_levels;
                let mut sum = [0_u64; 4];
                for by in 0..block {
                    let row = &src[((y0 + by) * sw_u + x0) * 4..][..block * 4];
                    for px in row.as_chunks::<4>().0 {
                        sum[0] += u64::from(lut[px[0] as usize]);
                        sum[1] += u64::from(lut[px[1] as usize]);
                        sum[2] += u64::from(lut[px[2] as usize]);
                        sum[3] += u64::from(px[3]);
                    }
                }
                let rgb_srgb = relic_core::color::linear_to_srgb([
                    (sum[0] as f32) * inv_norm,
                    (sum[1] as f32) * inv_norm,
                    (sum[2] as f32) * inv_norm,
                ]);
                out.push((rgb_srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((rgb_srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((rgb_srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push(((sum[3] + half) >> shift).min(255) as u8);
            }
        }
        return out;
    }

    for dy in 0..dh_u {
        let y0 = dy << skip_levels;
        for dx in 0..dw_u {
            let x0 = dx << skip_levels;
            let mut sum = [0_u64; 4];
            for by in 0..block {
                let row = &src[((y0 + by) * sw_u + x0) * 4..][..block * 4];
                for px in row.as_chunks::<4>().0 {
                    sum[0] += u64::from(px[0]);
                    sum[1] += u64::from(px[1]);
                    sum[2] += u64::from(px[2]);
                    sum[3] += u64::from(px[3]);
                }
            }
            out.push(((sum[0] + half) >> shift).min(255) as u8);
            out.push(((sum[1] + half) >> shift).min(255) as u8);
            out.push(((sum[2] + half) >> shift).min(255) as u8);
            out.push(((sum[3] + half) >> shift).min(255) as u8);
        }
    }
    out
}

fn extract_general_rgba8(
    src: &[u8],
    (sw_u, sh_u): (usize, usize),
    (dw_u, dh_u): (usize, usize),
    srgb: bool,
    normal_map: bool,
) -> Vec<u8> {
    let table = srgb_decode_table();
    let inv_sw = 1.0 / (sw_u as f32);
    let inv_sh = 1.0 / (sh_u as f32);
    let mut out = Vec::with_capacity(dw_u * dh_u * 4);
    for dy in 0..dh_u {
        let sy_first = (dy * sh_u) / dh_u;
        let sy_last = (((dy + 1) * sh_u).saturating_sub(1) / dh_u).min(sh_u - 1);
        for dx in 0..dw_u {
            let sx_first = (dx * sw_u) / dw_u;
            let sx_last = (((dx + 1) * sw_u).saturating_sub(1) / dw_u).min(sw_u - 1);
            if normal_map {
                let mut sum_n = Vec3::ZERO;
                let mut sum_a = 0.0_f32;
                for sy in sy_first..=sy_last {
                    let wy = ((dy + 1) * sh_u)
                        .min((sy + 1) * dh_u)
                        .saturating_sub((dy * sh_u).max(sy * dh_u))
                        as f32
                        * inv_sh;
                    if wy <= 0.0 {
                        continue;
                    }
                    for sx in sx_first..=sx_last {
                        let wx = ((dx + 1) * sw_u)
                            .min((sx + 1) * dw_u)
                            .saturating_sub((dx * sw_u).max(sx * dw_u))
                            as f32
                            * inv_sw;
                        let w = wx * wy;
                        if w <= 0.0 {
                            continue;
                        }
                        let px = &src[(sy * sw_u + sx) * 4..][..4];
                        let n = Vec3::new(
                            f32::from(px[0]) * (2.0 / 255.0) - 1.0,
                            f32::from(px[1]) * (2.0 / 255.0) - 1.0,
                            f32::from(px[2]) * (2.0 / 255.0) - 1.0,
                        );
                        sum_n += n * w;
                        sum_a += (f32::from(px[3]) / 255.0) * w;
                    }
                }
                let len_sq = sum_n.length_squared();
                let unit = if len_sq > 1e-12 {
                    sum_n / len_sq.sqrt()
                } else {
                    Vec3::Z
                };
                out.push(((unit.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push(((unit.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push(((unit.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((sum_a.clamp(0.0, 1.0) * 255.0).round() as u8);
            } else {
                let mut sum = [0.0_f32; 4];
                for sy in sy_first..=sy_last {
                    let wy = ((dy + 1) * sh_u)
                        .min((sy + 1) * dh_u)
                        .saturating_sub((dy * sh_u).max(sy * dh_u))
                        as f32
                        * inv_sh;
                    if wy <= 0.0 {
                        continue;
                    }
                    for sx in sx_first..=sx_last {
                        let wx = ((dx + 1) * sw_u)
                            .min((sx + 1) * dw_u)
                            .saturating_sub((dx * sw_u).max(sx * dw_u))
                            as f32
                            * inv_sw;
                        let w = wx * wy;
                        if w <= 0.0 {
                            continue;
                        }
                        let px = &src[(sy * sw_u + sx) * 4..][..4];
                        for c in 0..3 {
                            sum[c] += w * if srgb {
                                table[px[c] as usize]
                            } else {
                                f32::from(px[c]) / 255.0
                            };
                        }
                        sum[3] += w * (f32::from(px[3]) / 255.0);
                    }
                }
                let rgb = if srgb {
                    relic_core::color::linear_to_srgb([sum[0], sum[1], sum[2]])
                } else {
                    [sum[0], sum[1], sum[2]]
                };
                out.push((rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((sum[3].clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
    }
    out
}

pub(super) fn tier_mip_count(tex: &Texture2D, skip: u32, kind: StreamTexKind) -> u32 {
    if tex.filter() != TextureFilter::Linear {
        return 1;
    }
    if kind.can_reuse_stored_mips(tex) && tex.mip_level_count() > skip {
        return tex.mip_level_count() - skip;
    }
    if !tex.generate_mipmaps() {
        return 1;
    }
    let (cw, ch) = mip_extent(tex.width(), tex.height(), skip);
    full_mip_level_count(cw, ch)
}

pub(super) fn estimated_tier_byte_size(
    device: &wgpu::Device,
    tex: &Texture2D,
    skip: u32,
    kind: StreamTexKind,
) -> u64 {
    let srgb = kind.effective_srgb(tex);
    let mips = tier_mip_count(tex, skip, kind);
    if !kind.is_normal()
        && let Some(compressed) = tex.compressed()
        && compressed.level_count() >= skip.saturating_add(mips)
        && GpuTexture2D::compressed_upload_cost(device, compressed, srgb, skip, mips).is_some()
    {
        let fmt = compressed.format();
        let (bw, bh) = fmt.block_dimensions();
        let bb = fmt.block_bytes() as u64;
        let (cw, ch) = mip_extent(tex.width(), tex.height(), skip);
        return (0..mips)
            .map(|l| {
                let (mw, mh) = mip_extent(cw, ch, l);
                u64::from(mw.div_ceil(bw)) * u64::from(mh.div_ceil(bh)) * bb
            })
            .sum();
    }
    let (cw, ch) = mip_extent(tex.width(), tex.height(), skip);
    (0..mips)
        .map(|l| {
            let (mw, mh) = mip_extent(cw, ch, l);
            u64::from(mw) * u64::from(mh) * 4
        })
        .sum()
}

pub(super) fn promotion_upload_bytes(
    device: &wgpu::Device,
    tex: &Texture2D,
    old_skip: u32,
    new_skip: u32,
    kind: StreamTexKind,
) -> u64 {
    let delta = old_skip.saturating_sub(new_skip).max(1);
    let mips = tier_mip_count(tex, new_skip, kind);
    let write_count = delta.min(mips);
    let srgb = kind.effective_srgb(tex);
    if !kind.is_normal()
        && let Some(compressed) = tex.compressed()
        && compressed.level_count() >= new_skip.saturating_add(mips)
        && let Some(bytes) =
            GpuTexture2D::compressed_upload_cost(device, compressed, srgb, new_skip, write_count)
    {
        return bytes;
    }
    if kind.can_reuse_stored_mips(tex) && tex.mip_level_count() > new_skip {
        let mut sum = 0_u64;
        for l in 0..write_count {
            let (mw, mh) = mip_extent(tex.width(), tex.height(), new_skip + l);
            sum = sum.saturating_add(u64::from(mw) * u64::from(mh) * 4);
        }
        return sum;
    }
    let (nw, nh) = mip_extent(tex.width(), tex.height(), new_skip);
    u64::from(nw) * u64::from(nh) * 4
}

pub(super) fn upload_stream_tier_deferred(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    tex: &Texture2D,
    skip: u32,
    kind: StreamTexKind,
) -> (GpuTexture2D, Option<PendingUpload>, u64) {
    let (cw, ch) = mip_extent(tex.width(), tex.height(), skip);
    let srgb = kind.effective_srgb(tex);
    let mip_level_count = tier_mip_count(tex, skip, kind);
    let desc = GpuTextureDesc::new(cw, ch, srgb)
        .with_label(label)
        .with_wrap(tex.wrap().into())
        .with_filter(tex.filter().into())
        .with_mip_level_count(mip_level_count)
        .with_anisotropy(tex.anisotropy());

    let _trace = crate::perf_trace::scope_bytes(
        crate::perf_trace::TraceCategory::TextureUpload,
        label.to_owned(),
        u64::from(cw) * u64::from(ch) * 4,
    );

    if !kind.is_normal()
        && let Some(compressed) = tex.compressed()
        && compressed.level_count() >= skip.saturating_add(mip_level_count)
        && let Some((gpu, bytes)) =
            GpuTexture2D::from_compressed_at_level(device, queue, desc, compressed, skip, None)
    {
        return (gpu, None, bytes);
    }

    if kind.can_reuse_stored_mips(tex)
        && tex.mip_level_count() > skip
        && let Some(base) = tex.mip_level(skip)
    {
        let mut bytes = base.len() as u64;
        let gpu = GpuTexture2D::new(device, queue, desc, base)
            .with_supplied_levels(!tex.has_cpu_mipmaps());
        for level in 1..gpu.mip_level_count() {
            if let Some(mip_bytes) = tex.mip_level(skip + level) {
                gpu.write_mip_level(queue, level, mip_bytes);
                bytes = bytes.saturating_add(mip_bytes.len() as u64);
            }
        }
        return (gpu, None, bytes);
    }

    let extracted;
    let base_bytes: &[u8] = if skip == 0 {
        tex.rgba()
    } else {
        extracted = extract_mip_level_rgba8(
            tex.rgba(),
            (tex.width(), tex.height()),
            skip,
            srgb,
            kind.is_normal(),
        );
        &extracted
    };
    let uploaded = base_bytes.len() as u64;
    let gpu = GpuTexture2D::new(device, queue, desc, base_bytes);
    let pending = if gpu.mip_level_count() > 1 {
        Some(if kind.is_normal() {
            PendingUpload::NormalMips
        } else {
            PendingUpload::MipsOnly
        })
    } else {
        None
    };
    (gpu, pending, uploaded)
}

pub(super) fn promote_stream_tier_deferred(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    tex: &Texture2D,
    old_gpu: &GpuTexture2D,
    old_skip: u32,
    new_skip: u32,
    kind: StreamTexKind,
    old_has_unflushed_mips: bool,
) -> (GpuTexture2D, Option<PendingUpload>, u64) {
    let delta = old_skip.saturating_sub(new_skip);
    if delta == 0 {
        return upload_stream_tier_deferred(device, queue, label, tex, new_skip, kind);
    }
    let (nw, nh) = mip_extent(tex.width(), tex.height(), new_skip);
    let srgb = kind.effective_srgb(tex);
    let mip_level_count = tier_mip_count(tex, new_skip, kind);
    let desc = GpuTextureDesc::new(nw, nh, srgb)
        .with_label(label)
        .with_wrap(tex.wrap().into())
        .with_filter(tex.filter().into())
        .with_mip_level_count(mip_level_count)
        .with_anisotropy(tex.anisotropy());

    if !kind.is_normal()
        && let Some(compressed) = tex.compressed()
        && compressed.level_count() >= new_skip.saturating_add(mip_level_count)
    {
        let can_copy_tail = !old_has_unflushed_mips
            && mip_level_count > delta
            && old_gpu.compressed_format() == Some(compressed.format())
            && old_gpu.mip_level_count() == mip_level_count - delta;
        let write_limit = can_copy_tail.then_some(delta);
        if let Some((gpu, bytes)) = GpuTexture2D::from_compressed_at_level(
            device,
            queue,
            desc,
            compressed,
            new_skip,
            write_limit,
        ) {
            let pending = can_copy_tail.then(|| PendingUpload::CopyMipRange {
                source: old_gpu.texture().clone(),
                src_base_level: 0,
                dst_base_level: delta,
                level_count: mip_level_count - delta,
            });
            return (gpu, pending, bytes);
        }
    }

    if kind.can_reuse_stored_mips(tex)
        && tex.mip_level_count() > new_skip
        && let Some(base) = tex.mip_level(new_skip)
    {
        let can_copy_tail = !old_has_unflushed_mips
            && mip_level_count > delta
            && old_gpu.compressed_format().is_none()
            && old_gpu.mip_level_count() == mip_level_count - delta;
        let write_end = if can_copy_tail {
            delta
        } else {
            mip_level_count
        };
        let gpu = GpuTexture2D::new(device, queue, desc, base)
            .with_supplied_levels(!tex.has_cpu_mipmaps());
        let mut bytes = base.len() as u64;
        for level in 1..write_end {
            if let Some(mip_bytes) = tex.mip_level(new_skip + level) {
                gpu.write_mip_level(queue, level, mip_bytes);
                bytes = bytes.saturating_add(mip_bytes.len() as u64);
            }
        }
        let pending = can_copy_tail.then(|| PendingUpload::CopyMipRange {
            source: old_gpu.texture().clone(),
            src_base_level: 0,
            dst_base_level: delta,
            level_count: mip_level_count - delta,
        });
        return (gpu, pending, bytes);
    }

    upload_stream_tier_deferred(device, queue, label, tex, new_skip, kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pass_mip_extractor_matches_linear_srgb_normal_and_non_pow2_filters() {
        // 1. Power-of-two 1px sRGB checker (64x64 -> 16x16, skip=2): linear 0.5 -> ~188 sRGB.
        let checker = Texture2D::checkerboard(64, 64, 0xffffff, 0x000000);
        let tail = extract_mip_level_rgba8(checker.rgba(), (64, 64), 2, true, false);
        assert_eq!(tail.len(), 16 * 16 * 4);
        for px in tail.as_chunks::<4>().0 {
            assert!(px[0].abs_diff(188) <= 2, "expected ~188 sRGB, got {px:?}");
            assert_eq!(px[3], 255);
        }

        // 2. Power-of-two linear data (64x64 -> 16x16, skip=2): linear 0.5 -> byte 128.
        let linear_tail = extract_mip_level_rgba8(checker.rgba(), (64, 64), 2, false, false);
        for px in linear_tail.as_chunks::<4>().0 {
            assert!(px[0].abs_diff(128) <= 1, "expected ~128 linear, got {px:?}");
        }

        // 3. Tangent-space normal map renormalization (16x16 -> 4x4, skip=2).
        let pos_x = [
            ((0.6_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            128_u8,
            ((0.8_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            210_u8,
        ];
        let neg_x = [
            ((-0.6_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            128_u8,
            ((0.8_f32 * 0.5 + 0.5) * 255.0).round() as u8,
            190_u8,
        ];
        let mut nrm = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16 {
            for x in 0..16 {
                nrm.extend_from_slice(if (x + y) % 2 == 0 { &pos_x } else { &neg_x });
            }
        }
        let nrm_tail = extract_mip_level_rgba8(&nrm, (16, 16), 2, false, true);
        assert_eq!(nrm_tail.len(), 4 * 4 * 4);
        for px in nrm_tail.as_chunks::<4>().0 {
            assert!(px[0].abs_diff(128) <= 1);
            assert!(px[1].abs_diff(128) <= 1);
            assert!(px[2].abs_diff(255) <= 1);
            assert!(px[3].abs_diff(200) <= 1);
        }

        // 4. Non-power-of-two odd dimensions (33x17 -> 8x4, skip=2): compare against CPU chain.
        let mut odd_px = Vec::with_capacity(33 * 17 * 4);
        for i in 0..(33 * 17_u32) {
            odd_px.extend_from_slice(&[
                ((i * 37) % 251) as u8,
                ((i * 73) % 241) as u8,
                ((i * 19) % 233) as u8,
                255,
            ]);
        }
        let odd_tex = Texture2D::from_rgba8(33, 17, odd_px).with_cpu_mipmaps();
        let ref_mip2 = odd_tex.mip_level(2).expect("mip 2");
        let got_mip2 = extract_mip_level_rgba8(odd_tex.rgba(), (33, 17), 2, true, false);
        assert_eq!(got_mip2.len(), ref_mip2.len());
        let max_diff = got_mip2
            .iter()
            .zip(ref_mip2)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 4,
            "single-pass non-pow2 extraction should closely match multi-step box filter (max_diff={max_diff})"
        );
    }
}
