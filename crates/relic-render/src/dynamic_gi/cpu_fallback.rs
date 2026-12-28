//! CPU fallback probe evaluator for [`super::DynamicGiPass`] when WebGPU compute shaders or
//! storage textures are unavailable (`!supports_compute` or builds without `--features compute`).
//!
//! Evaluates a compact spherical Fibonacci ray set against [`super::proxy::GpuGiProxy`] on the CPU
//! and uploads `Rgba16Float` octahedral irradiance (`10 × 10` tiles) and Chebyshev moments
//! (`18 × 18` tiles) via [`wgpu::Queue::write_texture`], ensuring graceful zero-panic behavior on
//! downlevel adapters.

use std::f32::consts::PI;

use glam::{Mat4, Vec2, Vec3, Vec4};
use relic_core::{DYNAMIC_GI_IRRADIANCE_OCT_SIZE, DYNAMIC_GI_MOMENTS_OCT_SIZE, DynamicGiConfig};

use super::proxy::{ExtractedGiLighting, GI_SHAPE_OBB, GI_SHAPE_QUAD, GI_SHAPE_SPHERE, GpuGiProxy};
use crate::ibl::f32_to_f16_clamped;

const GOLDEN_ANGLE: f32 = 2.399_963_3;
const IRR_TILE: usize = (DYNAMIC_GI_IRRADIANCE_OCT_SIZE + 2) as usize;
const MOM_TILE: usize = (DYNAMIC_GI_MOMENTS_OCT_SIZE + 2) as usize;

/// Reusable scratch buffers for downlevel CPU probe evaluation and `Rgba16Float` texture upload.
#[derive(Debug, Default)]
pub(super) struct CpuGiFallback {
    irr_f32: Vec<[f32; 3]>,
    mom_f32: Vec<[f32; 2]>,
    irr_f16: Vec<u16>,
    mom_f16: Vec<u16>,
}

impl CpuGiFallback {
    #[expect(
        clippy::too_many_arguments,
        reason = "downlevel CPU fallback takes queue, config, resolved grid min, rotation rows, proxies, lighting, and target textures"
    )]
    pub(super) fn update_atlases(
        &mut self,
        queue: &wgpu::Queue,
        cfg: &DynamicGiConfig,
        grid_min: Vec3,
        rot_rows: [Vec3; 3],
        proxies: &[GpuGiProxy],
        lighting: &ExtractedGiLighting,
        probes_per_row: u32,
        irr_size: [u32; 2],
        mom_size: [u32; 2],
        irr_tex: &wgpu::Texture,
        mom_tex: &wgpu::Texture,
        hysteresis: f32,
    ) {
        let irr_px_count = (irr_size[0] * irr_size[1]) as usize;
        let mom_px_count = (mom_size[0] * mom_size[1]) as usize;
        let keep_history = hysteresis > 1e-4
            && self.irr_f32.len() == irr_px_count
            && self.mom_f32.len() == mom_px_count;
        if !keep_history {
            self.irr_f32.assign_len(irr_px_count, [0.0; 3]);
            self.mom_f32.assign_len(mom_px_count, [0.0; 2]);
        }

        let dims = cfg.grid_dims;
        let probe_count = (dims[0] * dims[1] * dims[2]) as usize;
        let ray_count = cfg.rays_per_probe.clamp(8, 32) as usize;
        let spacing = Vec3::from_array(cfg.probe_spacing);
        let max_dist = cfg.max_ray_distance;
        let max_probe_dist = spacing.length() * 1.75;
        let ppr = probes_per_row.max(1) as usize;
        let irr_w = irr_size[0] as usize;
        let mom_w = mom_size[0] as usize;

        let mut ray_dirs = [[0.0_f32; 3]; 32];
        for (r, slot) in ray_dirs.iter_mut().enumerate().take(ray_count) {
            let z = 1.0 - (2.0 * (r as f32 + 0.5)) / (ray_count as f32);
            let rad = (1.0 - z * z).max(0.0).sqrt();
            let phi = (r as f32) * GOLDEN_ANGLE;
            let raw = Vec3::new(rad * phi.cos(), z, rad * phi.sin());
            let d = Vec3::new(
                rot_rows[0].dot(raw),
                rot_rows[1].dot(raw),
                rot_rows[2].dot(raw),
            )
            .normalize_or(Vec3::Y);
            *slot = d.to_array();
        }

        let mut ray_rad = [[0.0_f32; 3]; 32];
        let mut ray_dist = [max_dist; 32];

        for pidx in 0..probe_count {
            let nxy = (dims[0] * dims[1]) as usize;
            let iz = pidx / nxy;
            let rem = pidx - iz * nxy;
            let iy = rem / (dims[0] as usize);
            let ix = rem - iy * (dims[0] as usize);
            let ro = grid_min + Vec3::new(ix as f32, iy as f32, iz as f32) * spacing;

            for r in 0..ray_count {
                let rd = Vec3::from_array(ray_dirs[r]);
                let (rad, dist) = trace_cpu_ray(ro, rd, max_dist, proxies, lighting, cfg);
                ray_rad[r] = rad;
                ray_dist[r] = dist;
            }

            let col = pidx % ppr;
            let row = pidx / ppr;
            let irr_base_x = col * IRR_TILE;
            let irr_base_y = row * IRR_TILE;
            let s_irr = DYNAMIC_GI_IRRADIANCE_OCT_SIZE as usize;

            for ty in 0..s_irr {
                for tx in 0..s_irr {
                    let oct = Vec2::new(
                        ((tx as f32 + 0.5) / s_irr as f32) * 2.0 - 1.0,
                        ((ty as f32 + 0.5) / s_irr as f32) * 2.0 - 1.0,
                    );
                    let tdir = oct_to_dir(oct);
                    let mut sum = [0.0_f32; 3];
                    let mut w_sum = 0.0_f32;
                    for r in 0..ray_count {
                        let w = tdir.dot(Vec3::from_array(ray_dirs[r])).max(0.0);
                        if w > 1e-5 {
                            sum[0] += ray_rad[r][0] * w;
                            sum[1] += ray_rad[r][1] * w;
                            sum[2] += ray_rad[r][2] * w;
                            w_sum += w;
                        }
                    }
                    let new_v = if w_sum > 1e-5 {
                        [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum]
                    } else {
                        [0.0; 3]
                    };
                    let dst = (irr_base_y + 1 + ty) * irr_w + (irr_base_x + 1 + tx);
                    let prev = self.irr_f32[dst];
                    self.irr_f32[dst] = if keep_history {
                        [
                            new_v[0] + (prev[0] - new_v[0]) * hysteresis,
                            new_v[1] + (prev[1] - new_v[1]) * hysteresis,
                            new_v[2] + (prev[2] - new_v[2]) * hysteresis,
                        ]
                    } else {
                        new_v
                    };
                }
            }
            copy_oct_border_3(&mut self.irr_f32, irr_w, irr_base_x, irr_base_y, s_irr);

            let mom_base_x = col * MOM_TILE;
            let mom_base_y = row * MOM_TILE;
            let s_mom = DYNAMIC_GI_MOMENTS_OCT_SIZE as usize;
            for ty in 0..s_mom {
                for tx in 0..s_mom {
                    let oct = Vec2::new(
                        ((tx as f32 + 0.5) / s_mom as f32) * 2.0 - 1.0,
                        ((ty as f32 + 0.5) / s_mom as f32) * 2.0 - 1.0,
                    );
                    let tdir = oct_to_dir(oct);
                    let mut sum_m = [0.0_f32; 2];
                    let mut w_sum = 0.0_f32;
                    for r in 0..ray_count {
                        let c = tdir.dot(Vec3::from_array(ray_dirs[r])).max(0.0);
                        if c > 1e-3 {
                            let w = c.powi(16);
                            let d = ray_dist[r].min(max_probe_dist);
                            sum_m[0] += d * w;
                            sum_m[1] += d * d * w;
                            w_sum += w;
                        }
                    }
                    let new_m = if w_sum > 1e-6 {
                        [sum_m[0] / w_sum, sum_m[1] / w_sum]
                    } else {
                        [max_probe_dist, max_probe_dist * max_probe_dist]
                    };
                    let dst = (mom_base_y + 1 + ty) * mom_w + (mom_base_x + 1 + tx);
                    let prev = self.mom_f32[dst];
                    self.mom_f32[dst] = if keep_history {
                        [
                            new_m[0] + (prev[0] - new_m[0]) * hysteresis,
                            new_m[1] + (prev[1] - new_m[1]) * hysteresis,
                        ]
                    } else {
                        new_m
                    };
                }
            }
            copy_oct_border_2(&mut self.mom_f32, mom_w, mom_base_x, mom_base_y, s_mom);
        }

        let alpha_one = f32_to_f16_clamped(1.0);
        let zero_f16 = f32_to_f16_clamped(0.0);
        self.irr_f16.resize(irr_px_count * 4, 0);
        for (i, rgb) in self.irr_f32.iter().enumerate() {
            self.irr_f16[i * 4] = f32_to_f16_clamped(rgb[0].clamp(0.0, 64.0));
            self.irr_f16[i * 4 + 1] = f32_to_f16_clamped(rgb[1].clamp(0.0, 64.0));
            self.irr_f16[i * 4 + 2] = f32_to_f16_clamped(rgb[2].clamp(0.0, 64.0));
            self.irr_f16[i * 4 + 3] = alpha_one;
        }
        self.mom_f16.resize(mom_px_count * 4, 0);
        for (i, m) in self.mom_f32.iter().enumerate() {
            self.mom_f16[i * 4] = f32_to_f16_clamped(m[0].clamp(0.0, 250.0));
            self.mom_f16[i * 4 + 1] = f32_to_f16_clamped(m[1].clamp(0.0, 62_500.0));
            self.mom_f16[i * 4 + 2] = zero_f16;
            self.mom_f16[i * 4 + 3] = alpha_one;
        }

        queue.write_texture(
            irr_tex.as_image_copy(),
            bytemuck::cast_slice(&self.irr_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(irr_size[0] * 8),
                rows_per_image: Some(irr_size[1]),
            },
            wgpu::Extent3d {
                width: irr_size[0],
                height: irr_size[1],
                depth_or_array_layers: 1,
            },
        );
        queue.write_texture(
            mom_tex.as_image_copy(),
            bytemuck::cast_slice(&self.mom_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mom_size[0] * 8),
                rows_per_image: Some(mom_size[1]),
            },
            wgpu::Extent3d {
                width: mom_size[0],
                height: mom_size[1],
                depth_or_array_layers: 1,
            },
        );
    }
}

trait VecAssignExt<T: Copy> {
    fn assign_len(&mut self, len: usize, fill: T);
}

impl<T: Copy> VecAssignExt<T> for Vec<T> {
    fn assign_len(&mut self, len: usize, fill: T) {
        self.clear();
        self.resize(len, fill);
    }
}

fn oct_to_dir(oct: Vec2) -> Vec3 {
    let mut v = Vec3::new(oct.x, oct.y, 1.0 - oct.x.abs() - oct.y.abs());
    if v.z < 0.0 {
        let sx = if v.x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if v.y >= 0.0 { 1.0 } else { -1.0 };
        v.x = (1.0 - oct.y.abs()) * sx;
        v.y = (1.0 - oct.x.abs()) * sy;
    }
    v.normalize_or(Vec3::Z)
}

fn copy_oct_border_3(buf: &mut [[f32; 3]], stride: usize, bx: usize, by: usize, s: usize) {
    for k in 0..s {
        buf[by * stride + (bx + 1 + k)] = buf[(by + 1) * stride + (bx + s - k)];
        buf[(by + s + 1) * stride + (bx + 1 + k)] = buf[(by + s) * stride + (bx + s - k)];
        buf[(by + 1 + k) * stride + bx] = buf[(by + s - k) * stride + (bx + 1)];
        buf[(by + 1 + k) * stride + (bx + s + 1)] = buf[(by + s - k) * stride + (bx + s)];
    }
    buf[by * stride + bx] = buf[(by + s) * stride + (bx + s)];
    buf[by * stride + (bx + s + 1)] = buf[(by + s) * stride + (bx + 1)];
    buf[(by + s + 1) * stride + bx] = buf[(by + 1) * stride + (bx + s)];
    buf[(by + s + 1) * stride + (bx + s + 1)] = buf[(by + 1) * stride + (bx + 1)];
}

fn copy_oct_border_2(buf: &mut [[f32; 2]], stride: usize, bx: usize, by: usize, s: usize) {
    for k in 0..s {
        buf[by * stride + (bx + 1 + k)] = buf[(by + 1) * stride + (bx + s - k)];
        buf[(by + s + 1) * stride + (bx + 1 + k)] = buf[(by + s) * stride + (bx + s - k)];
        buf[(by + 1 + k) * stride + bx] = buf[(by + s - k) * stride + (bx + 1)];
        buf[(by + 1 + k) * stride + (bx + s + 1)] = buf[(by + s - k) * stride + (bx + s)];
    }
    buf[by * stride + bx] = buf[(by + s) * stride + (bx + s)];
    buf[by * stride + (bx + s + 1)] = buf[(by + s) * stride + (bx + 1)];
    buf[(by + s + 1) * stride + bx] = buf[(by + 1) * stride + (bx + s)];
    buf[(by + s + 1) * stride + (bx + s + 1)] = buf[(by + 1) * stride + (bx + 1)];
}

fn cpu_intersect_proxy(
    p: &GpuGiProxy,
    ro: Vec3,
    rd: Vec3,
    max_t: f32,
    shadow: bool,
) -> Option<(f32, Vec3)> {
    let sc = Vec3::new(p.world_sphere[0], p.world_sphere[1], p.world_sphere[2]);
    let sr = p.world_sphere[3];
    let oc = sc - ro;
    let proj = oc.dot(rd);
    if proj + sr <= 0.0 || proj - sr >= max_t || (oc.length_squared() - proj * proj) > sr * sr {
        return None;
    }
    let w = Mat4::from_cols_array_2d(&p.inv_world);
    let lro = (w * Vec4::new(ro.x, ro.y, ro.z, 1.0)).truncate();
    let lrd = (w * Vec4::new(rd.x, rd.y, rd.z, 0.0)).truncate();
    let kind = p.shape_params[3];
    let double_sided = ((p.albedo_flags[3] + 0.25) as u32 & 2) != 0;

    if (kind - GI_SHAPE_OBB).abs() < 0.5 || kind > 2.5 {
        let h = Vec3::new(p.shape_params[0], p.shape_params[1], p.shape_params[2]);
        let safe = Vec3::new(
            if lrd.x < 0.0 {
                lrd.x.min(-1e-8)
            } else {
                lrd.x.max(1e-8)
            },
            if lrd.y < 0.0 {
                lrd.y.min(-1e-8)
            } else {
                lrd.y.max(1e-8)
            },
            if lrd.z < 0.0 {
                lrd.z.min(-1e-8)
            } else {
                lrd.z.max(1e-8)
            },
        );
        let inv = Vec3::ONE / safe;
        let t0 = (-h - lro) * inv;
        let t1 = (h - lro) * inv;
        let tmin = t0.min(t1);
        let tmax = t0.max(t1);
        let t_near = tmin.max_element();
        let t_far = tmax.min_element();
        if t_far < 1e-4 || t_near > t_far || t_near >= max_t {
            return None;
        }
        if t_near < 1e-4 {
            return (!shadow && !double_sided).then_some((0.005, Vec3::Y));
        }
        let ln = if tmin.x >= tmin.y && tmin.x >= tmin.z {
            Vec3::new(if lrd.x > 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0)
        } else if tmin.y >= tmin.z {
            Vec3::new(0.0, if lrd.y > 0.0 { -1.0 } else { 1.0 }, 0.0)
        } else {
            Vec3::new(0.0, 0.0, if lrd.z > 0.0 { -1.0 } else { 1.0 })
        };
        let wn = w.transpose().transform_vector3(ln).normalize_or(Vec3::Y);
        Some((t_near, wn))
    } else if (kind - GI_SHAPE_SPHERE).abs() < 0.5 {
        let r = p.shape_params[0].max(1e-4);
        let a = lrd.length_squared();
        if a <= 1e-12 {
            return None;
        }
        let hb = lro.dot(lrd);
        let c = lro.length_squared() - r * r;
        let disc = hb * hb - a * c;
        if disc < 0.0 {
            return None;
        }
        let tn = (-hb - disc.sqrt()) / a;
        if tn >= 1e-4 && tn < max_t {
            let ln = (lro + lrd * tn).normalize_or(Vec3::Y);
            let wn = w.transpose().transform_vector3(ln).normalize_or(Vec3::Y);
            Some((tn, wn))
        } else {
            None
        }
    } else if (kind - GI_SHAPE_QUAD).abs() < 0.5 {
        if lrd.y.abs() <= 1e-7 || (!double_sided && lrd.y >= 0.0) {
            return None;
        }
        let t = -lro.y / lrd.y;
        if t < 1e-4 || t >= max_t {
            return None;
        }
        let hp = lro + lrd * t;
        if hp.x.abs() > p.shape_params[0] || hp.z.abs() > p.shape_params[2] {
            return None;
        }
        let ln = Vec3::new(0.0, if lrd.y > 0.0 { -1.0 } else { 1.0 }, 0.0);
        let wn = w.transpose().transform_vector3(ln).normalize_or(Vec3::Y);
        Some((t, wn))
    } else {
        None
    }
}

fn trace_cpu_ray(
    ro: Vec3,
    rd: Vec3,
    max_dist: f32,
    proxies: &[GpuGiProxy],
    lighting: &ExtractedGiLighting,
    cfg: &DynamicGiConfig,
) -> ([f32; 3], f32) {
    let mut best_t = max_dist;
    let mut best_n = Vec3::Y;
    let mut best_idx = None;
    for (i, p) in proxies.iter().enumerate() {
        if let Some((t, wn)) = cpu_intersect_proxy(p, ro, rd, best_t, false) {
            best_t = t;
            best_n = wn;
            best_idx = Some(i);
            if t <= 0.006 {
                return ([0.0; 3], 0.01);
            }
        }
    }
    let Some(hit_i) = best_idx else {
        let t = (rd.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let sky = [
            (lighting.sky_ground[0] + (lighting.sky_up[0] - lighting.sky_ground[0]) * t)
                * cfg.sky_intensity,
            (lighting.sky_ground[1] + (lighting.sky_up[1] - lighting.sky_ground[1]) * t)
                * cfg.sky_intensity,
            (lighting.sky_ground[2] + (lighting.sky_up[2] - lighting.sky_ground[2]) * t)
                * cfg.sky_intensity,
        ];
        return (sky, max_dist);
    };

    let p = &proxies[hit_i];
    let mut n = best_n;
    if n.dot(rd) > 0.0 {
        n = -n;
    }
    let hit_pos = ro + rd * best_t;
    let albedo = Vec3::new(p.albedo_flags[0], p.albedo_flags[1], p.albedo_flags[2]);
    let mut rad = Vec3::new(
        p.emissive_rough[0],
        p.emissive_rough[1],
        p.emissive_rough[2],
    );
    let shadow_ro = hit_pos + n * 0.03;

    for light in lighting.lights.iter().take(lighting.light_count as usize) {
        let kind = light.pos_kind[3];
        let lcol = Vec3::new(
            light.color_intensity[0],
            light.color_intensity[1],
            light.color_intensity[2],
        ) * light.color_intensity[3];
        if kind < 0.5 {
            let ldir = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2])
                .normalize_or(Vec3::Y);
            let ndl = n.dot(ldir);
            if ndl > 1e-4 && !cpu_any_shadow(proxies, shadow_ro, ldir, max_dist) {
                rad += albedo * (1.0 / PI) * lcol * ndl;
            }
        } else if kind < 2.5 {
            let lpos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
            let delta = lpos - hit_pos;
            let dist = delta.length().max(1e-4);
            let ldir = delta / dist;
            let ndl = n.dot(ldir);
            if ndl > 1e-4 {
                let mut att = 1.0 / (dist * dist).max(0.04);
                let range = light.dir_range[3];
                if range > 0.0 {
                    if dist >= range {
                        att = 0.0;
                    } else {
                        let r2 = (dist / range) * (dist / range);
                        let win = (1.0 - r2 * r2).max(0.0);
                        att *= win * win;
                    }
                }
                if att * ndl > 1e-5
                    && !cpu_any_shadow(proxies, shadow_ro, ldir, (dist - 0.04).max(0.02))
                {
                    rad += albedo * (1.0 / PI) * lcol * (att * ndl);
                }
            }
        }
    }

    (rad.clamp(Vec3::ZERO, Vec3::splat(64.0)).to_array(), best_t)
}

fn cpu_any_shadow(proxies: &[GpuGiProxy], ro: Vec3, rd: Vec3, max_t: f32) -> bool {
    proxies.iter().any(|p| {
        ((p.albedo_flags[3] + 0.25) as u32 & 1) != 0
            && cpu_intersect_proxy(p, ro, rd, max_t, true).is_some()
    })
}
