//! SoA splat geometry, AABB frustum classification, and 4-wide SIMD projection / pre-culling.

use glam::{Mat4, Vec3, Vec4};
use relic_core::{Aabb, GaussianSplatCloud};

pub(super) const LO_BITS: u32 = 10;
pub(super) const HI_BITS: u32 = 12;
pub(super) const LO_BUCKETS: usize = 1 << LO_BITS;
pub(super) const HI_BUCKETS: usize = 1 << HI_BITS;
pub(super) const LO_MASK: u32 = (LO_BUCKETS as u32) - 1;

/// Bitmask returned by [`classify_aabb_frustum`]: bit `0..=3` = side plane `i` clips the AABB,
/// bit `4` = near/far depth range clips the AABB. Zero means every splat is inside the frustum.
pub(super) const DEPTH_CLIP_BIT: u8 = 1 << 4;

/// SoA CPU-side splat geometry kept for frustum pre-culling and depth sorting.
#[derive(Debug)]
pub(super) struct CpuSplatData {
    pub(super) pos_x: Vec<f32>,
    pub(super) pos_y: Vec<f32>,
    pub(super) pos_z: Vec<f32>,
    pub(super) radii: Vec<f32>,
    pub(super) opacities: Vec<f32>,
    pub(super) min_cloud_opacity: f32,
    pub(super) max_radius: f32,
}

impl CpuSplatData {
    /// Extracts SoA position, conservative 3σ bounding radius, and opacity arrays from `cloud`.
    pub(super) fn from_cloud(cloud: &GaussianSplatCloud) -> Self {
        let n = cloud.len();
        let mut pos_x = Vec::with_capacity(n);
        let mut pos_y = Vec::with_capacity(n);
        let mut pos_z = Vec::with_capacity(n);
        let mut radii = Vec::with_capacity(n);
        let mut opacities = Vec::with_capacity(n);
        let mut min_cloud_opacity = 1.0_f32;
        let mut max_radius = 0.0_f32;
        for splat in &cloud.splats {
            let r = 3.0 * splat.scale.abs().max_element();
            let r = if r.is_finite() { r } else { 0.0 };
            let op = if splat.opacity.is_finite() && splat.position.is_finite() {
                splat.opacity.clamp(0.0, 1.0)
            } else {
                0.0
            };
            pos_x.push(splat.position.x);
            pos_y.push(splat.position.y);
            pos_z.push(splat.position.z);
            radii.push(r);
            opacities.push(op);
            min_cloud_opacity = min_cloud_opacity.min(op);
            max_radius = max_radius.max(r);
        }
        Self {
            pos_x,
            pos_y,
            pos_z,
            radii,
            opacities,
            min_cloud_opacity,
            max_radius,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.pos_x.len()
    }
}

/// View/projection parameters needed by the inner projection & culling kernels.
#[derive(Clone, Copy)]
pub(super) struct CullParams {
    pub(super) depth_row: Vec4,
    r2: Vec4,
    r3: Vec4,
    /// When true, `cz = depth_z_a * d + depth_z_b` and `cw = depth_w_c * d + depth_w_d`.
    simple_depth_proj: bool,
    depth_z_a: f32,
    depth_z_b: f32,
    depth_w_c: f32,
    depth_w_d: f32,
    active_planes: [Vec4; 4],
    active_plane_count: usize,
    check_depth: bool,
    needs_opacity_filter: bool,
    min_opacity: f32,
}

impl CullParams {
    pub(super) fn new(
        depth_row: Vec4,
        proj: &Mat4,
        clip_from_model: &Mat4,
        side_planes: &[Vec4; 4],
        clip_mask: u8,
        needs_opacity_filter: bool,
        min_opacity: f32,
    ) -> Self {
        let mut active_planes = [Vec4::ZERO; 4];
        let mut active_plane_count = 0;
        for (i, &plane) in side_planes.iter().enumerate() {
            if (clip_mask & (1 << i)) != 0 {
                active_planes[active_plane_count] = plane;
                active_plane_count += 1;
            }
        }
        let simple_depth_proj = proj.x_axis.z == 0.0
            && proj.y_axis.z == 0.0
            && proj.x_axis.w == 0.0
            && proj.y_axis.w == 0.0;
        Self {
            depth_row,
            r2: clip_from_model.row(2),
            r3: clip_from_model.row(3),
            simple_depth_proj,
            depth_z_a: proj.z_axis.z,
            depth_z_b: proj.w_axis.z,
            depth_w_c: proj.z_axis.w,
            depth_w_d: proj.w_axis.w,
            active_planes,
            active_plane_count,
            check_depth: (clip_mask & DEPTH_CLIP_BIT) != 0,
            needs_opacity_filter,
            min_opacity,
        }
    }

    #[inline]
    pub(super) fn needs_cull(&self) -> bool {
        self.active_plane_count > 0 || self.check_depth || self.needs_opacity_filter
    }
}

/// Maps a float depth to a 22-bit monotonic integer key (`sortable_bits(d) >> 10`).
///
/// Preserves full sign, 8-bit exponent, and top 13 mantissa bits (~0.012% relative precision);
/// `NaN` maps to `0` (sorts first).
#[inline(always)]
pub(super) fn depth_key_22(value: f32) -> u32 {
    if value.is_nan() {
        return 0;
    }
    let bits = value.to_bits();
    let sortable = if (bits as i32) < 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    };
    sortable >> (32 - (LO_BITS + HI_BITS))
}

/// 4-wide SIMD projection for a contiguous slice when no culling is needed.
pub(super) fn project_chunk_all(
    pos_x: &[f32],
    pos_y: &[f32],
    pos_z: &[f32],
    depth_row: Vec4,
    keys_out: &mut [u32],
    hist_lo: Option<&mut [u32; LO_BUCKETS]>,
    hist_hi: &mut [u32; HI_BUCKETS],
) {
    let dx4 = Vec4::splat(depth_row.x);
    let dy4 = Vec4::splat(depth_row.y);
    let dz4 = Vec4::splat(depth_row.z);
    let dw4 = Vec4::splat(depth_row.w);

    let (xs, xs_rem) = pos_x.as_chunks::<4>();
    let (ys, ys_rem) = pos_y.as_chunks::<4>();
    let (zs, zs_rem) = pos_z.as_chunks::<4>();
    let (ks, ks_rem) = keys_out.as_chunks_mut::<4>();

    if let Some(h_lo) = hist_lo {
        for (((xc, yc), zc), kc) in xs.iter().zip(ys).zip(zs).zip(ks) {
            let [d0, d1, d2, d3] = (Vec4::from_array(*xc) * dx4
                + Vec4::from_array(*yc) * dy4
                + Vec4::from_array(*zc) * dz4
                + dw4)
                .to_array();
            let k0 = depth_key_22(d0);
            let k1 = depth_key_22(d1);
            let k2 = depth_key_22(d2);
            let k3 = depth_key_22(d3);
            *kc = [k0, k1, k2, k3];
            h_lo[(k0 & LO_MASK) as usize] += 1;
            hist_hi[(k0 >> LO_BITS) as usize] += 1;
            h_lo[(k1 & LO_MASK) as usize] += 1;
            hist_hi[(k1 >> LO_BITS) as usize] += 1;
            h_lo[(k2 & LO_MASK) as usize] += 1;
            hist_hi[(k2 >> LO_BITS) as usize] += 1;
            h_lo[(k3 & LO_MASK) as usize] += 1;
            hist_hi[(k3 >> LO_BITS) as usize] += 1;
        }
        for (((&x, &y), &z), k_out) in xs_rem.iter().zip(ys_rem).zip(zs_rem).zip(ks_rem) {
            let k = depth_key_22(depth_row.x * x + depth_row.y * y + depth_row.z * z + depth_row.w);
            *k_out = k;
            h_lo[(k & LO_MASK) as usize] += 1;
            hist_hi[(k >> LO_BITS) as usize] += 1;
        }
    } else {
        for (((xc, yc), zc), kc) in xs.iter().zip(ys).zip(zs).zip(ks) {
            let [d0, d1, d2, d3] = (Vec4::from_array(*xc) * dx4
                + Vec4::from_array(*yc) * dy4
                + Vec4::from_array(*zc) * dz4
                + dw4)
                .to_array();
            let k0 = depth_key_22(d0);
            let k1 = depth_key_22(d1);
            let k2 = depth_key_22(d2);
            let k3 = depth_key_22(d3);
            *kc = [k0, k1, k2, k3];
            hist_hi[(k0 >> LO_BITS) as usize] += 1;
            hist_hi[(k1 >> LO_BITS) as usize] += 1;
            hist_hi[(k2 >> LO_BITS) as usize] += 1;
            hist_hi[(k3 >> LO_BITS) as usize] += 1;
        }
        for (((&x, &y), &z), k_out) in xs_rem.iter().zip(ys_rem).zip(zs_rem).zip(ks_rem) {
            let k = depth_key_22(depth_row.x * x + depth_row.y * y + depth_row.z * z + depth_row.w);
            *k_out = k;
            hist_hi[(k >> LO_BITS) as usize] += 1;
        }
    }
}

/// 4-wide SIMD active-plane frustum + optional opacity culling and projection for `range`.
pub(super) fn project_chunk_culled(
    data: &CpuSplatData,
    range: std::ops::Range<usize>,
    params: &CullParams,
    keys_out: &mut [u32],
    indices_out: &mut [u32],
    mut hist_lo: Option<&mut [u32; LO_BUCKETS]>,
    hist_hi: &mut [u32; HI_BUCKETS],
) -> usize {
    let base_start = range.start;
    let pos_x = &data.pos_x[range.clone()];
    let pos_y = &data.pos_y[range.clone()];
    let pos_z = &data.pos_z[range.clone()];
    let radii = &data.radii[range.clone()];
    let opacities = &data.opacities[range];

    let dx4 = Vec4::splat(params.depth_row.x);
    let dy4 = Vec4::splat(params.depth_row.y);
    let dz4 = Vec4::splat(params.depth_row.z);
    let dw4 = Vec4::splat(params.depth_row.w);
    let min_op4 = Vec4::splat(params.min_opacity);

    let za4 = Vec4::splat(params.depth_z_a);
    let zb4 = Vec4::splat(params.depth_z_b);
    let wc4 = Vec4::splat(params.depth_w_c);
    let wd4 = Vec4::splat(params.depth_w_d);

    let r2x = Vec4::splat(params.r2.x);
    let r2y = Vec4::splat(params.r2.y);
    let r2z = Vec4::splat(params.r2.z);
    let r2w = Vec4::splat(params.r2.w);
    let r3x = Vec4::splat(params.r3.x);
    let r3y = Vec4::splat(params.r3.y);
    let r3z = Vec4::splat(params.r3.z);
    let r3w = Vec4::splat(params.r3.w);

    let px = params.active_planes.map(|p| Vec4::splat(p.x));
    let py = params.active_planes.map(|p| Vec4::splat(p.y));
    let pz = params.active_planes.map(|p| Vec4::splat(p.z));
    let pw = params.active_planes.map(|p| Vec4::splat(p.w));

    let (xs, xs_rem) = pos_x.as_chunks::<4>();
    let (ys, ys_rem) = pos_y.as_chunks::<4>();
    let (zs, zs_rem) = pos_z.as_chunks::<4>();
    let (rs, rs_rem) = radii.as_chunks::<4>();
    let (ops, ops_rem) = opacities.as_chunks::<4>();

    let mut out_len = 0usize;

    for chunk_idx in 0..xs.len() {
        let mut mask = 0b1111u32;
        if params.needs_opacity_filter {
            mask &= Vec4::from_array(ops[chunk_idx]).cmpge(min_op4).bitmask();
            if mask == 0 {
                continue;
            }
        }
        let x4 = Vec4::from_array(xs[chunk_idx]);
        let y4 = Vec4::from_array(ys[chunk_idx]);
        let z4 = Vec4::from_array(zs[chunk_idx]);

        if params.active_plane_count > 0 {
            let neg_r = -Vec4::from_array(rs[chunk_idx]);
            for p in 0..params.active_plane_count {
                let dist = x4 * px[p] + y4 * py[p] + z4 * pz[p] + pw[p];
                mask &= dist.cmpge(neg_r).bitmask();
                if mask == 0 {
                    break;
                }
            }
            if mask == 0 {
                continue;
            }
        }

        let d4_vec = x4 * dx4 + y4 * dy4 + z4 * dz4 + dw4;
        if params.check_depth {
            let (cz, cw) = if params.simple_depth_proj {
                (d4_vec * za4 + zb4, d4_vec * wc4 + wd4)
            } else {
                (
                    x4 * r2x + y4 * r2y + z4 * r2z + r2w,
                    x4 * r3x + y4 * r3y + z4 * r3z + r3w,
                )
            };
            mask &= (cw.cmpgt(Vec4::ZERO) & cz.cmpge(Vec4::ZERO) & cz.cmple(cw)).bitmask();
            if mask == 0 {
                continue;
            }
        }

        let d4 = d4_vec.to_array();
        let base = (base_start + chunk_idx * 4) as u32;
        if mask == 0b1111 {
            let k0 = depth_key_22(d4[0]);
            let k1 = depth_key_22(d4[1]);
            let k2 = depth_key_22(d4[2]);
            let k3 = depth_key_22(d4[3]);
            let dk = &mut keys_out[out_len..out_len + 4];
            let di = &mut indices_out[out_len..out_len + 4];
            dk[0] = k0;
            dk[1] = k1;
            dk[2] = k2;
            dk[3] = k3;
            di[0] = base;
            di[1] = base + 1;
            di[2] = base + 2;
            di[3] = base + 3;
            hist_hi[(k0 >> LO_BITS) as usize] += 1;
            hist_hi[(k1 >> LO_BITS) as usize] += 1;
            hist_hi[(k2 >> LO_BITS) as usize] += 1;
            hist_hi[(k3 >> LO_BITS) as usize] += 1;
            if let Some(h_lo) = hist_lo.as_deref_mut() {
                h_lo[(k0 & LO_MASK) as usize] += 1;
                h_lo[(k1 & LO_MASK) as usize] += 1;
                h_lo[(k2 & LO_MASK) as usize] += 1;
                h_lo[(k3 & LO_MASK) as usize] += 1;
            }
            out_len += 4;
        } else {
            for (lane, &d) in d4.iter().enumerate() {
                if (mask & (1 << lane)) != 0 {
                    let k = depth_key_22(d);
                    keys_out[out_len] = k;
                    indices_out[out_len] = base + lane as u32;
                    hist_hi[(k >> LO_BITS) as usize] += 1;
                    if let Some(h_lo) = hist_lo.as_deref_mut() {
                        h_lo[(k & LO_MASK) as usize] += 1;
                    }
                    out_len += 1;
                }
            }
        }
    }

    let rem_base = (base_start + xs.len() * 4) as u32;
    for i in 0..xs_rem.len() {
        if params.needs_opacity_filter && ops_rem[i] < params.min_opacity {
            continue;
        }
        let c4 = Vec4::new(xs_rem[i], ys_rem[i], zs_rem[i], 1.0);
        let neg_r = -rs_rem[i];
        let mut inside = true;
        for p in 0..params.active_plane_count {
            if params.active_planes[p].dot(c4) < neg_r {
                inside = false;
                break;
            }
        }
        if !inside {
            continue;
        }
        let d = params.depth_row.dot(c4);
        if params.check_depth {
            let (cz, cw) = if params.simple_depth_proj {
                (
                    params.depth_z_a * d + params.depth_z_b,
                    params.depth_w_c * d + params.depth_w_d,
                )
            } else {
                (params.r2.dot(c4), params.r3.dot(c4))
            };
            if cw <= 0.0 || cz < 0.0 || cz > cw {
                continue;
            }
        }
        let k = depth_key_22(d);
        keys_out[out_len] = k;
        indices_out[out_len] = rem_base + i as u32;
        hist_hi[(k >> LO_BITS) as usize] += 1;
        if let Some(h_lo) = hist_lo.as_deref_mut() {
            h_lo[(k & LO_MASK) as usize] += 1;
        }
        out_len += 1;
    }

    out_len
}

/// Extracts four normalized model-space side frustum planes (left, right, bottom, top) from
/// `clip_from_model`, padded outward by 2 pixels to cover the `LOW_PASS` sub-pixel blur kernel.
pub(super) fn extract_side_planes(clip_from_model: &Mat4, viewport: [f32; 2]) -> [Vec4; 4] {
    let min_dim = viewport[0].min(viewport[1]).max(1.0);
    let pad = 1.0 + 4.0 / min_dim;
    let r0 = clip_from_model.row(0);
    let r1 = clip_from_model.row(1);
    let r3 = clip_from_model.row(3) * pad;
    let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1];
    raw.map(|p| {
        let len = p.truncate().length();
        if len > 1e-8 && len.is_finite() {
            p / len
        } else {
            Vec4::new(0.0, 0.0, 0.0, 1.0)
        }
    })
}

/// Deterministic 64-bit FNV-1a hash of a slice of `u32` words for view-dependent sort cache keys.
pub(super) fn hash_u32_slice(words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        h ^= u64::from(w);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Classifies an AABB against the near/far planes of `clip_from_model` and the four side planes.
/// Returns `(any_visible, clip_mask)` where `clip_mask == 0` means the entire AABB is inside.
pub(super) fn classify_aabb_frustum(
    bounds: Aabb,
    max_radius: f32,
    clip_from_model: &Mat4,
    side_planes: &[Vec4; 4],
) -> (bool, u8) {
    let pad = Vec3::splat(max_radius);
    let min = bounds.min - pad;
    let max = bounds.max + pad;
    let mut clip_mask = 0u8;
    for (i, plane) in side_planes.iter().enumerate() {
        let px = if plane.x >= 0.0 { max.x } else { min.x };
        let py = if plane.y >= 0.0 { max.y } else { min.y };
        let pz = if plane.z >= 0.0 { max.z } else { min.z };
        if plane.x * px + plane.y * py + plane.z * pz + plane.w < 0.0 {
            return (false, 0);
        }
        let nx = if plane.x >= 0.0 { min.x } else { max.x };
        let ny = if plane.y >= 0.0 { min.y } else { max.y };
        let nz = if plane.z >= 0.0 { min.z } else { max.z };
        if plane.x * nx + plane.y * ny + plane.z * nz + plane.w < 0.0 {
            clip_mask |= 1 << i;
        }
    }
    // Check near (clip.z >= 0, clip.w > 0) and far (clip.w - clip.z >= 0) against the 8 center corners.
    let r2 = clip_from_model.row(2);
    let r3 = clip_from_model.row(3);
    let mut any_depth_ok = false;
    let mut all_depth_ok = true;
    for corner in 0..8u32 {
        let p = Vec4::new(
            if corner & 1 == 0 {
                bounds.min.x
            } else {
                bounds.max.x
            },
            if corner & 2 == 0 {
                bounds.min.y
            } else {
                bounds.max.y
            },
            if corner & 4 == 0 {
                bounds.min.z
            } else {
                bounds.max.z
            },
            1.0,
        );
        let cz = r2.dot(p);
        let cw = r3.dot(p);
        if cw > 0.0 && cz >= 0.0 && cz <= cw {
            any_depth_ok = true;
        } else {
            all_depth_ok = false;
        }
    }
    if !all_depth_ok {
        clip_mask |= DEPTH_CLIP_BIT;
    }
    (any_depth_ok || clip_mask != 0, clip_mask)
}

#[cfg(feature = "compute")]
pub(super) fn gpu_sort_cache_key(
    view_model: &Mat4,
    proj: &Mat4,
    depth_row: Vec4,
    viewport: [f32; 2],
    min_op_bits: u32,
    frustum_cull: bool,
) -> [u32; 8] {
    let [x, y, z, w] = depth_row.to_array().map(f32::to_bits);
    let mut words = [0u32; 36];
    for (i, f) in view_model.to_cols_array().into_iter().enumerate() {
        words[i] = f.to_bits();
    }
    for (i, f) in proj.to_cols_array().into_iter().enumerate() {
        words[16 + i] = f.to_bits();
    }
    words[32] = viewport[0].to_bits();
    words[33] = viewport[1].to_bits();
    words[34] = min_op_bits;
    words[35] = u32::from(frustum_cull);
    let h = hash_u32_slice(&words);
    [
        x,
        y,
        z,
        w,
        h as u32,
        (h >> 32) as u32,
        min_op_bits,
        u32::from(frustum_cull),
    ]
}

pub(super) fn cpu_sort_cache_key(
    clip_from_model: &Mat4,
    depth_row: Vec4,
    viewport: [f32; 2],
    min_op_bits: u32,
    frustum_cull: bool,
    all_inside: bool,
    any_visible: bool,
) -> [u32; 8] {
    let [x, y, z, _] = depth_row.to_array().map(f32::to_bits);
    if frustum_cull && !all_inside {
        let mut words = [0u32; 19];
        for (i, f) in clip_from_model.to_cols_array().into_iter().enumerate() {
            words[i] = f.to_bits();
        }
        words[16] = viewport[0].min(viewport[1]).to_bits();
        words[17] = min_op_bits;
        words[18] = u32::from(any_visible);
        let h = hash_u32_slice(&words);
        [x, y, z, 1, h as u32, (h >> 32) as u32, min_op_bits, 0]
    } else {
        [x, y, z, 0, min_op_bits, 0, 0, 0]
    }
}
