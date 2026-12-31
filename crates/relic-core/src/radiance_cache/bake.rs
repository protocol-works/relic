//! Fast deterministic CPU 3D SDF + multi-bounce Surface Radiance Cache baker (`4 × 4 × 4`
//! 1-Lipschitz brick culling, bounding-sphere squared-distance rejection, far-field brick corner
//! interpolation, 2-bounce proxy radiosity, 4-level 3D mip pyramid, and IEEE-754 `f16` encoding).

use glam::{Quat, Vec3};

use super::{MAX_SURFACE_CACHE_MIPS, SurfaceCacheMip, SurfaceProxy, SurfaceProxyShape};
use crate::raycast::Aabb;

const BRICK_SIZE: u32 = 4;

/// Encodes an `f32` into IEEE-754 binary16 (`u16` bit pattern) using round-to-nearest-even.
#[inline]
#[must_use]
pub fn encode_sdf_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    if exp > 112 {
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
        let m = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let round_bit = 1_u32 << (shift - 1);
        let sticky = m & (round_bit - 1);
        let q = m >> shift;
        let lsb = q & 1;
        let rounded = q + u32::from((m & round_bit) != 0 && (sticky != 0 || lsb != 0));
        return sign | (rounded as u16);
    }
    sign
}

/// Decodes an IEEE-754 binary16 `u16` bit pattern back to `f32`.
#[inline]
#[must_use]
pub fn decode_sdf_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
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
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

#[derive(Clone, Copy)]
struct PreppedProxy {
    shape: SurfaceProxyShape,
    center: Vec3,
    bound_radius: f32,
    ax: Vec3,
    ay: Vec3,
    az: Vec3,
    albedo_rgba8: [u8; 4],
    diffuse_albedo: Vec3,
    base_radiance: Vec3,
    metallic_f16: u16,
    base_rad_f16: [u16; 4],
}

impl PreppedProxy {
    #[inline]
    fn eval_sdf(&self, p: Vec3) -> f32 {
        let rel = p - self.center;
        let q = Vec3::new(rel.dot(self.ax), rel.dot(self.ay), rel.dot(self.az));
        self.shape.signed_distance(q)
    }

    #[inline]
    fn approx_outward_normal(&self, p: Vec3) -> Vec3 {
        let rel = p - self.center;
        let q = Vec3::new(rel.dot(self.ax), rel.dot(self.ay), rel.dot(self.az));
        let local_n = match self.shape {
            SurfaceProxyShape::Box { half_extents } => {
                let d = q.abs() - half_extents;
                if d.x >= d.y && d.x >= d.z {
                    Vec3::new(q.x.signum(), 0.0, 0.0)
                } else if d.y >= d.z {
                    Vec3::new(0.0, q.y.signum(), 0.0)
                } else {
                    Vec3::new(0.0, 0.0, q.z.signum())
                }
            }
            SurfaceProxyShape::Sphere { .. } => q.normalize_or(Vec3::Y),
            SurfaceProxyShape::Capsule { half_segment, .. } => {
                let cy = q.y.clamp(-half_segment, half_segment);
                Vec3::new(q.x, q.y - cy, q.z).normalize_or(Vec3::Y)
            }
            SurfaceProxyShape::Cylinder {
                radius,
                half_height,
            } => {
                let radial = (q.x * q.x + q.z * q.z).sqrt();
                if (radial - radius) >= (q.y.abs() - half_height) && radial > 1e-5 {
                    Vec3::new(q.x / radial, 0.0, q.z / radial)
                } else {
                    Vec3::new(0.0, q.y.signum(), 0.0)
                }
            }
        };
        (self.ax * local_n.x + self.ay * local_n.y + self.az * local_n.z).normalize_or(Vec3::Y)
    }
}

#[derive(Clone, Copy)]
struct EmitterSource {
    center: Vec3,
    power_rgb: Vec3,
    radius_sq: f32,
}

fn inflate_subvoxel_shape(shape: SurfaceProxyShape, min_half: f32) -> SurfaceProxyShape {
    match shape {
        SurfaceProxyShape::Box { half_extents } => SurfaceProxyShape::Box {
            half_extents: half_extents.abs().max(Vec3::splat(min_half)),
        },
        SurfaceProxyShape::Sphere { radius } => SurfaceProxyShape::Sphere {
            radius: radius.abs().max(min_half),
        },
        SurfaceProxyShape::Capsule {
            radius,
            half_segment,
        } => SurfaceProxyShape::Capsule {
            radius: radius.abs().max(min_half),
            half_segment: half_segment.abs(),
        },
        SurfaceProxyShape::Cylinder {
            radius,
            half_height,
        } => SurfaceProxyShape::Cylinder {
            radius: radius.abs().max(min_half),
            half_height: half_height.abs().max(min_half),
        },
    }
}

#[inline]
fn quantize_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn eval_active_min(wp: Vec3, active: &[usize], prepped: &[PreppedProxy]) -> (usize, f32) {
    let first = active.first().copied().unwrap_or(0);
    let mut best_i = first;
    let mut best_d = prepped[first].eval_sdf(wp);
    for &cand in active.iter().skip(1) {
        let p = &prepped[cand];
        if best_d >= 0.0 {
            let reach = best_d + p.bound_radius;
            if (wp - p.center).length_squared() >= reach * reach {
                continue;
            }
        }
        let d = p.eval_sdf(wp);
        if d < best_d {
            best_d = d;
            best_i = cand;
        }
    }
    (best_i, best_d)
}

pub(super) fn bake_volume_arrays(
    bounds: Aabb,
    dims: [u32; 3],
    bounce_intensity: f32,
    proxies: &[SurfaceProxy],
) -> (Vec<u16>, Vec<SurfaceCacheMip>, Vec3) {
    let [nx, ny, nz] = dims;
    let total = (nx * ny * nz) as usize;
    let span = (bounds.max - bounds.min).max(Vec3::splat(1.0));
    let voxel_size = span / Vec3::new(nx as f32, ny as f32, nz as f32);
    let min_half = (voxel_size.min_element() * 0.44).max(1e-3);

    if proxies.is_empty() {
        let far_f16 = encode_sdf_f16(span.length().min(60_000.0));
        let sdf_f16 = vec![far_f16; total];
        let mip0 = SurfaceCacheMip {
            dims,
            albedo_rgba8: vec![[0, 0, 0, 255]; total],
            radiance_rgba16f: vec![[0, 0, 0, 0]; total],
        };
        let mips = build_mip_chain(mip0);
        return (sdf_f16, mips, voxel_size);
    }

    let mut prepped = Vec::with_capacity(proxies.len());
    let mut emitters = Vec::new();
    for proxy in proxies {
        let rot = if proxy.rotation.is_finite() && proxy.rotation.length_squared() > 1e-8 {
            proxy.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let albedo = Vec3::from_array(proxy.albedo).clamp(Vec3::ZERO, Vec3::ONE);
        let emissive = Vec3::from_array(proxy.emissive).clamp(Vec3::ZERO, Vec3::splat(64.0));
        let rough = if proxy.roughness.is_finite() {
            proxy.roughness.clamp(0.02, 1.0)
        } else {
            0.5
        };
        let metal = if proxy.metallic.is_finite() {
            proxy.metallic.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let diffuse_albedo = albedo * (1.0 - metal * 0.85);
        let area = proxy.shape.surface_area().clamp(0.05, 64.0);
        if emissive.max_element() > 1e-3 {
            let eff_r = (area / (4.0 * std::f32::consts::PI)).sqrt().max(0.35);
            emitters.push(EmitterSource {
                center: proxy.position,
                power_rgb: emissive * (area * 0.14 * bounce_intensity),
                radius_sq: eff_r * eff_r + 0.35,
            });
        }
        let metallic_f16 = encode_sdf_f16(metal);
        let inflated = inflate_subvoxel_shape(proxy.shape, min_half);
        let bound_radius = match inflated {
            SurfaceProxyShape::Sphere { radius } => radius,
            _ => inflated.local_half_extents().length(),
        };
        prepped.push(PreppedProxy {
            shape: inflated,
            center: proxy.position,
            bound_radius,
            ax: rot * Vec3::X,
            ay: rot * Vec3::Y,
            az: rot * Vec3::Z,
            albedo_rgba8: [
                quantize_u8(albedo.x),
                quantize_u8(albedo.y),
                quantize_u8(albedo.z),
                quantize_u8(rough),
            ],
            diffuse_albedo,
            base_radiance: emissive,
            metallic_f16,
            base_rad_f16: [
                encode_sdf_f16(emissive.x),
                encode_sdf_f16(emissive.y),
                encode_sdf_f16(emissive.z),
                metallic_f16,
            ],
        });
    }

    if emitters.len() > 16 {
        emitters.sort_by(|a, b| {
            b.power_rgb
                .max_element()
                .total_cmp(&a.power_rgb.max_element())
        });
        emitters.truncate(16);
    }

    if !emitters.is_empty() && bounce_intensity > 1e-3 {
        let mut bounce1 = vec![Vec3::ZERO; prepped.len()];
        for (idx, p) in prepped.iter().enumerate() {
            if p.diffuse_albedo.max_element() <= 1e-3 {
                continue;
            }
            let mut acc = Vec3::ZERO;
            for em in &emitters {
                let d2 = (em.center - p.center).length_squared();
                if d2 > 1e-4 {
                    acc += em.power_rgb / (d2 + em.radius_sq);
                }
            }
            bounce1[idx] = p.diffuse_albedo * acc * 0.35;
        }
        for (idx, p) in prepped.iter_mut().enumerate() {
            let mut b2 = Vec3::ZERO;
            if p.diffuse_albedo.max_element() > 1e-3 {
                for (j, &b1) in bounce1.iter().enumerate() {
                    if j == idx || b1.max_element() <= 1e-3 {
                        continue;
                    }
                    let d2 = (proxies[j].position - p.center).length_squared();
                    b2 += b1 * (bounce_intensity * 0.25 / (d2 + 1.5));
                }
            }
            p.base_radiance += p.diffuse_albedo * b2;
            p.base_rad_f16 = [
                encode_sdf_f16(p.base_radiance.x),
                encode_sdf_f16(p.base_radiance.y),
                encode_sdf_f16(p.base_radiance.z),
                p.metallic_f16,
            ];
        }
    }

    let bx_count = nx.div_ceil(BRICK_SIZE);
    let by_count = ny.div_ceil(BRICK_SIZE);
    let bz_count = nz.div_ceil(BRICK_SIZE);
    let brick_world = voxel_size * (BRICK_SIZE as f32);
    let brick_half_diag = 0.5 * brick_world.length();
    let cull_slack = 2.0 * brick_half_diag + 1e-3;
    let surface_band = brick_half_diag + voxel_size.length() * 1.25;
    let voxel_surface_band = voxel_size.max_element() * 1.65;
    let shell_inner = voxel_size.max_element() * 0.95;
    let shell_outer = voxel_size.max_element() * 2.25;
    let inv_shell_span = 1.0 / (shell_outer - shell_inner).max(1e-4);
    let far_interp_band = (1.15 * brick_half_diag).max(shell_outer + brick_half_diag);

    let workers = crate::parallel::available_threads().min(6);
    let slabs = crate::parallel::parallel_map_on(workers, bz_count as usize, 2, |bz_usize| {
        let bz = bz_usize as u32;
        let z0 = bz * BRICK_SIZE;
        let z1 = (z0 + BRICK_SIZE).min(nz);
        let slab_voxels = ((z1 - z0) * ny * nx) as usize;
        let mut slab_sdf = vec![0_u16; slab_voxels];
        let mut slab_alb = vec![[0_u8; 4]; slab_voxels];
        let mut slab_rad = vec![[0_u16; 4]; slab_voxels];
        let mut active_indices = Vec::with_capacity(prepped.len());
        let mut center_dists = vec![0.0_f32; prepped.len()];
        let mut local_emitters = Vec::with_capacity(emitters.len());

        for by in 0..by_count {
            let y0 = by * BRICK_SIZE;
            let y1 = (y0 + BRICK_SIZE).min(ny);
            for bx in 0..bx_count {
                let x0 = bx * BRICK_SIZE;
                let x1 = (x0 + BRICK_SIZE).min(nx);

                let bc = bounds.min
                    + Vec3::new(
                        (x0 + x1) as f32 * 0.5,
                        (y0 + y1) as f32 * 0.5,
                        (z0 + z1) as f32 * 0.5,
                    ) * voxel_size;

                let mut d_min_center = f32::INFINITY;
                let mut center_best = 0_usize;
                for (i, p) in prepped.iter().enumerate() {
                    if d_min_center >= 0.0 {
                        let reach = d_min_center + p.bound_radius + cull_slack;
                        if (bc - p.center).length_squared() >= reach * reach {
                            center_dists[i] = f32::INFINITY;
                            continue;
                        }
                    }
                    let d = p.eval_sdf(bc);
                    center_dists[i] = d;
                    if d < d_min_center {
                        d_min_center = d;
                        center_best = i;
                    }
                }

                let threshold = d_min_center + cull_slack;
                active_indices.clear();
                active_indices.push(center_best);
                for (i, &d) in center_dists.iter().enumerate() {
                    if i != center_best && d <= threshold {
                        active_indices.push(i);
                    }
                }

                if d_min_center > far_interp_band
                    && (x1 - x0) == BRICK_SIZE
                    && (y1 - y0) == BRICK_SIZE
                    && (z1 - z0) == BRICK_SIZE
                {
                    let xs = [
                        bounds.min.x + (x0 as f32 + 0.5) * voxel_size.x,
                        bounds.min.x + ((x0 + 3) as f32 + 0.5) * voxel_size.x,
                    ];
                    let ys = [
                        bounds.min.y + (y0 as f32 + 0.5) * voxel_size.y,
                        bounds.min.y + ((y0 + 3) as f32 + 0.5) * voxel_size.y,
                    ];
                    let zs = [
                        bounds.min.z + (z0 as f32 + 0.5) * voxel_size.z,
                        bounds.min.z + ((z0 + 3) as f32 + 0.5) * voxel_size.z,
                    ];
                    let mut cd = [[[0.0_f32; 2]; 2]; 2];
                    let mut ci = [[[0_usize; 2]; 2]; 2];
                    for kz in 0..2 {
                        for ky in 0..2 {
                            for kx in 0..2 {
                                let (bi, bd) = eval_active_min(
                                    Vec3::new(xs[kx], ys[ky], zs[kz]),
                                    &active_indices,
                                    &prepped,
                                );
                                ci[kz][ky][kx] = bi;
                                cd[kz][ky][kx] = bd;
                            }
                        }
                    }
                    const W: [f32; 4] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
                    for (lz, &fz) in W.iter().enumerate() {
                        let z_off = (lz as u32 * ny) * nx;
                        let kz = usize::from(lz >= 2);
                        for (ly, &fy) in W.iter().enumerate() {
                            let iy = y0 + ly as u32;
                            let row_off = (z_off + iy * nx) as usize;
                            let ky = usize::from(ly >= 2);
                            let c00_0 = cd[0][0][0] * (1.0 - fy) + cd[0][1][0] * fy;
                            let c10_0 = cd[0][0][1] * (1.0 - fy) + cd[0][1][1] * fy;
                            let c00_1 = cd[1][0][0] * (1.0 - fy) + cd[1][1][0] * fy;
                            let c10_1 = cd[1][0][1] * (1.0 - fy) + cd[1][1][1] * fy;
                            let left = c00_0 * (1.0 - fz) + c00_1 * fz;
                            let right = c10_0 * (1.0 - fz) + c10_1 * fz;
                            for (lx, &fx) in W.iter().enumerate() {
                                let idx = row_off + (x0 + lx as u32) as usize;
                                slab_sdf[idx] = encode_sdf_f16(left + (right - left) * fx);
                                let winner = &prepped[ci[kz][ky][usize::from(lx >= 2)]];
                                slab_alb[idx] = winner.albedo_rgba8;
                            }
                        }
                    }
                    continue;
                }

                let near_surface = !emitters.is_empty() && d_min_center.abs() <= surface_band;
                local_emitters.clear();
                if near_surface {
                    for em in &emitters {
                        let d2 = (em.center - bc).length_squared();
                        if em.power_rgb.max_element() > 0.008 * (d2 + em.radius_sq) {
                            local_emitters.push(*em);
                        }
                    }
                }

                for iz in z0..z1 {
                    let wz = bounds.min.z + (iz as f32 + 0.5) * voxel_size.z;
                    let z_off = ((iz - z0) * ny) * nx;
                    for iy in y0..y1 {
                        let wy = bounds.min.y + (iy as f32 + 0.5) * voxel_size.y;
                        let row_off = (z_off + iy * nx) as usize;
                        for ix in x0..x1 {
                            let wx = bounds.min.x + (ix as f32 + 0.5) * voxel_size.x;
                            let wp = Vec3::new(wx, wy, wz);
                            let (best_i, best_d) = eval_active_min(wp, &active_indices, &prepped);

                            let idx = row_off + ix as usize;
                            slab_sdf[idx] = encode_sdf_f16(best_d);
                            let winner = &prepped[best_i];
                            slab_alb[idx] = winner.albedo_rgba8;

                            if best_d >= shell_outer {
                                continue;
                            }
                            let shell_w = if best_d <= shell_inner {
                                1.0
                            } else {
                                let t = ((best_d - shell_inner) * inv_shell_span).clamp(0.0, 1.0);
                                (1.0 - t) * (1.0 - t)
                            };

                            if !local_emitters.is_empty()
                                && best_d.abs() <= voxel_surface_band
                                && winner.diffuse_albedo.max_element() > 1e-3
                            {
                                let n = winner.approx_outward_normal(wp);
                                let mut bounce_irr = Vec3::ZERO;
                                for em in &local_emitters {
                                    let to_em = em.center - wp;
                                    let dist_sq = to_em.length_squared();
                                    if dist_sq > 1e-3 {
                                        let dir = to_em * dist_sq.sqrt().recip();
                                        let facing = n.dot(dir) * 0.5 + 0.5;
                                        bounce_irr +=
                                            em.power_rgb * (facing / (dist_sq + em.radius_sq));
                                    }
                                }
                                let rad = ((winner.base_radiance
                                    + winner.diffuse_albedo * bounce_irr)
                                    * shell_w)
                                    .min(Vec3::splat(65_000.0));
                                slab_rad[idx] = [
                                    encode_sdf_f16(rad.x),
                                    encode_sdf_f16(rad.y),
                                    encode_sdf_f16(rad.z),
                                    winner.metallic_f16,
                                ];
                            } else if shell_w >= 0.999 {
                                slab_rad[idx] = winner.base_rad_f16;
                            } else {
                                let rad = winner.base_radiance * shell_w;
                                slab_rad[idx] = [
                                    encode_sdf_f16(rad.x),
                                    encode_sdf_f16(rad.y),
                                    encode_sdf_f16(rad.z),
                                    winner.metallic_f16,
                                ];
                            }
                        }
                    }
                }
            }
        }
        (slab_sdf, slab_alb, slab_rad)
    });

    let mut sdf_f16 = Vec::with_capacity(total);
    let mut albedo_rgba8 = Vec::with_capacity(total);
    let mut radiance_rgba16f = Vec::with_capacity(total);
    for (s_sdf, s_alb, s_rad) in slabs {
        sdf_f16.extend_from_slice(&s_sdf);
        albedo_rgba8.extend_from_slice(&s_alb);
        radiance_rgba16f.extend_from_slice(&s_rad);
    }

    let mip0 = SurfaceCacheMip {
        dims,
        albedo_rgba8,
        radiance_rgba16f,
    };
    let mips = build_mip_chain(mip0);
    (sdf_f16, mips, voxel_size)
}

fn build_mip_chain(mip0: SurfaceCacheMip) -> Vec<SurfaceCacheMip> {
    let mut mips = Vec::with_capacity(MAX_SURFACE_CACHE_MIPS);
    mips.push(mip0);

    while mips.len() < MAX_SURFACE_CACHE_MIPS {
        let Some(prev) = mips.last() else {
            break;
        };
        let [px, py, pz] = prev.dims;
        if px <= 2 && py <= 2 && pz <= 2 {
            break;
        }
        let nx = (px / 2).max(1);
        let ny = (py / 2).max(1);
        let nz = (pz / 2).max(1);
        let count = (nx * ny * nz) as usize;
        let mut albedo = vec![[0_u8; 4]; count];
        let mut radiance = vec![[0_u16; 4]; count];

        for iz in 0..nz {
            let sz0 = (iz * 2).min(pz - 1);
            let sz1 = (iz * 2 + 1).min(pz - 1);
            for iy in 0..ny {
                let sy0 = (iy * 2).min(py - 1);
                let sy1 = (iy * 2 + 1).min(py - 1);
                for ix in 0..nx {
                    let sx0 = (ix * 2).min(px - 1);
                    let sx1 = (ix * 2 + 1).min(px - 1);
                    let base_sidx = ((sz0 * py + sy0) * px + sx0) as usize;
                    let a0 = prev.albedo_rgba8[base_sidx];
                    let r0 = prev.radiance_rgba16f[base_sidx];
                    let coords = [
                        base_sidx,
                        ((sz0 * py + sy0) * px + sx1) as usize,
                        ((sz0 * py + sy1) * px + sx0) as usize,
                        ((sz0 * py + sy1) * px + sx1) as usize,
                        ((sz1 * py + sy0) * px + sx0) as usize,
                        ((sz1 * py + sy0) * px + sx1) as usize,
                        ((sz1 * py + sy1) * px + sx0) as usize,
                        ((sz1 * py + sy1) * px + sx1) as usize,
                    ];

                    let mut uniform = true;
                    for &sidx in coords.iter().skip(1) {
                        if prev.albedo_rgba8[sidx] != a0 || prev.radiance_rgba16f[sidx] != r0 {
                            uniform = false;
                            break;
                        }
                    }
                    let didx = ((iz * ny + iy) * nx + ix) as usize;
                    if uniform {
                        albedo[didx] = a0;
                        radiance[didx] = r0;
                        continue;
                    }

                    let mut sum_alb = [0_u32; 4];
                    let mut sum_rad = [0.0_f32; 4];
                    for &sidx in &coords {
                        let a = prev.albedo_rgba8[sidx];
                        for c in 0..4 {
                            sum_alb[c] += u32::from(a[c]);
                        }
                        let r = prev.radiance_rgba16f[sidx];
                        if (r[0] | r[1] | r[2] | r[3]) != 0 {
                            for c in 0..4 {
                                sum_rad[c] += decode_sdf_f16(r[c]);
                            }
                        }
                    }
                    albedo[didx] = [
                        ((sum_alb[0] + 4) >> 3) as u8,
                        ((sum_alb[1] + 4) >> 3) as u8,
                        ((sum_alb[2] + 4) >> 3) as u8,
                        ((sum_alb[3] + 4) >> 3) as u8,
                    ];
                    radiance[didx] = [
                        encode_sdf_f16(sum_rad[0] * 0.125),
                        encode_sdf_f16(sum_rad[1] * 0.125),
                        encode_sdf_f16(sum_rad[2] * 0.125),
                        encode_sdf_f16(sum_rad[3] * 0.125),
                    ];
                }
            }
        }
        mips.push(SurfaceCacheMip {
            dims: [nx, ny, nz],
            albedo_rgba8: albedo,
            radiance_rgba16f: radiance,
        });
    }
    mips
}

fn trilinear_coords(dims: [u32; 3], bounds: Aabb, world_pos: Vec3) -> ([u32; 3], [u32; 3], Vec3) {
    let span = (bounds.max - bounds.min).max(Vec3::splat(1e-4));
    let uvw = ((world_pos - bounds.min) / span).clamp(Vec3::ZERO, Vec3::ONE);
    let d_f = Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32);
    let tc = (uvw * d_f - Vec3::splat(0.5)).clamp(Vec3::ZERO, (d_f - Vec3::ONE).max(Vec3::ZERO));
    let base = tc.floor();
    let frac = tc - base;
    let i0 = [base.x as u32, base.y as u32, base.z as u32];
    let i1 = [
        (i0[0] + 1).min(dims[0].saturating_sub(1)),
        (i0[1] + 1).min(dims[1].saturating_sub(1)),
        (i0[2] + 1).min(dims[2].saturating_sub(1)),
    ];
    (i0, i1, frac)
}

pub(super) fn sample_trilinear_sdf(
    sdf_f16: &[u16],
    dims: [u32; 3],
    bounds: Aabb,
    world_pos: Vec3,
) -> f32 {
    if sdf_f16.is_empty() {
        return 0.0;
    }
    let [nx, ny, _] = dims;
    let (i0, i1, f) = trilinear_coords(dims, bounds, world_pos);
    let at = |x: u32, y: u32, z: u32| -> f32 {
        let idx = ((z * ny + y) * nx + x) as usize;
        decode_sdf_f16(sdf_f16.get(idx).copied().unwrap_or(0))
    };
    let c00 = at(i0[0], i0[1], i0[2]) * (1.0 - f.x) + at(i1[0], i0[1], i0[2]) * f.x;
    let c10 = at(i0[0], i1[1], i0[2]) * (1.0 - f.x) + at(i1[0], i1[1], i0[2]) * f.x;
    let c01 = at(i0[0], i0[1], i1[2]) * (1.0 - f.x) + at(i1[0], i0[1], i1[2]) * f.x;
    let c11 = at(i0[0], i1[1], i1[2]) * (1.0 - f.x) + at(i1[0], i1[1], i1[2]) * f.x;
    let c0 = c00 * (1.0 - f.y) + c10 * f.y;
    let c1 = c01 * (1.0 - f.y) + c11 * f.y;
    c0 * (1.0 - f.z) + c1 * f.z
}

pub(super) fn sample_trilinear_albedo(
    albedo: &[[u8; 4]],
    dims: [u32; 3],
    bounds: Aabb,
    world_pos: Vec3,
) -> [f32; 3] {
    if albedo.is_empty() {
        return [0.0; 3];
    }
    let [nx, ny, _] = dims;
    let (i0, i1, f) = trilinear_coords(dims, bounds, world_pos);
    let at = |x: u32, y: u32, z: u32| -> Vec3 {
        let idx = ((z * ny + y) * nx + x) as usize;
        let px = albedo.get(idx).copied().unwrap_or([0; 4]);
        Vec3::new(
            f32::from(px[0]) * (1.0 / 255.0),
            f32::from(px[1]) * (1.0 / 255.0),
            f32::from(px[2]) * (1.0 / 255.0),
        )
    };
    let c00 = at(i0[0], i0[1], i0[2]).lerp(at(i1[0], i0[1], i0[2]), f.x);
    let c10 = at(i0[0], i1[1], i0[2]).lerp(at(i1[0], i1[1], i0[2]), f.x);
    let c01 = at(i0[0], i0[1], i1[2]).lerp(at(i1[0], i0[1], i1[2]), f.x);
    let c11 = at(i0[0], i1[1], i1[2]).lerp(at(i1[0], i1[1], i1[2]), f.x);
    c00.lerp(c10, f.y).lerp(c01.lerp(c11, f.y), f.z).to_array()
}

pub(super) fn sample_trilinear_radiance(
    radiance: &[[u16; 4]],
    dims: [u32; 3],
    bounds: Aabb,
    world_pos: Vec3,
) -> [f32; 3] {
    if radiance.is_empty() {
        return [0.0; 3];
    }
    let [nx, ny, _] = dims;
    let (i0, i1, f) = trilinear_coords(dims, bounds, world_pos);
    let at = |x: u32, y: u32, z: u32| -> Vec3 {
        let idx = ((z * ny + y) * nx + x) as usize;
        let px = radiance.get(idx).copied().unwrap_or([0; 4]);
        Vec3::new(
            decode_sdf_f16(px[0]),
            decode_sdf_f16(px[1]),
            decode_sdf_f16(px[2]),
        )
    };
    let c00 = at(i0[0], i0[1], i0[2]).lerp(at(i1[0], i0[1], i0[2]), f.x);
    let c10 = at(i0[0], i1[1], i0[2]).lerp(at(i1[0], i1[1], i0[2]), f.x);
    let c01 = at(i0[0], i0[1], i1[2]).lerp(at(i1[0], i0[1], i1[2]), f.x);
    let c11 = at(i0[0], i1[1], i1[2]).lerp(at(i1[0], i1[1], i1[2]), f.x);
    c00.lerp(c10, f.y).lerp(c01.lerp(c11, f.y), f.z).to_array()
}
