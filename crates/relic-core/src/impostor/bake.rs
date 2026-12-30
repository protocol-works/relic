//! Deterministic CPU multi-view orthographic rasterizer and border dilator for [`ImpostorAtlas`].

use glam::{Mat4, Vec2, Vec3};

use crate::color::linear_to_srgb;
use crate::texture::{Texture2D, TextureFilter, TextureWrap};

use super::{ImpostorAtlas, ImpostorBakeConfig, ImpostorBakePart, clamp_finite};

#[derive(Clone, Debug)]
struct WorldTri {
    p: [Vec3; 3],
    n: [Vec3; 3],
    uv: [Vec2; 3],
    part_idx: usize,
}

pub(super) fn bake_impostor_atlas(
    parts: &[ImpostorBakePart],
    cfg: ImpostorBakeConfig,
) -> ImpostorAtlas {
    let grid = cfg.grid_size;
    let tile = cfg.tile_size;
    let ss = cfg.supersample;
    let atlas_dim = grid * tile;

    let (tris, center, radius) = collect_triangles_and_sphere(parts);
    let total_px = (atlas_dim * atlas_dim) as usize;
    let mut albedo_rgba = vec![0_u8; total_px * 4];
    let mut normal_depth_rgba = vec![0_u8; total_px * 4];
    // Initialize empty normal_depth pixels to `+Y` normal and center-plane depth `0.5`.
    for px in normal_depth_rgba.as_chunks_mut::<4>().0 {
        px[0] = 128;
        px[1] = 255;
        px[2] = 128;
        px[3] = 128;
    }

    if tris.is_empty() {
        let albedo_alpha = Texture2D::from_rgba8(atlas_dim, atlas_dim, albedo_rgba)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Linear)
            .with_generate_mipmaps(false);
        let normal_depth = Texture2D::from_linear_rgba8(atlas_dim, atlas_dim, normal_depth_rgba)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_filter(TextureFilter::Linear)
            .with_generate_mipmaps(false);
        return ImpostorAtlas {
            albedo_alpha,
            normal_depth,
            mode: cfg.mode,
            grid_size: grid,
            tile_size: tile,
            center,
            radius,
        };
    }

    let hi = (tile * ss) as usize;
    let hi_count = hi * hi;
    let mut zbuf = vec![f32::INFINITY; hi_count];
    let mut hi_rgb = vec![[0.0_f32; 3]; hi_count];
    let mut hi_cov = vec![0.0_f32; hi_count];
    let mut hi_nrm = vec![Vec3::Y; hi_count];

    let mut tile_rgb = vec![[0.0_f32; 3]; (tile * tile) as usize];
    let mut tile_alpha = vec![0.0_f32; (tile * tile) as usize];
    let mut tile_nrm = vec![Vec3::Y; (tile * tile) as usize];
    let mut tile_depth = vec![0.5_f32; (tile * tile) as usize];
    let mut dilate_mask = vec![false; (tile * tile) as usize];
    let mut next_rgb = vec![[0.0_f32; 3]; (tile * tile) as usize];
    let mut next_nrm = vec![Vec3::Y; (tile * tile) as usize];
    let mut next_depth = vec![0.5_f32; (tile * tile) as usize];
    let mut next_mask = vec![false; (tile * tile) as usize];

    let inv_radius = 1.0 / radius;
    let hi_f = hi as f32;

    for gy in 0..grid {
        for gx in 0..grid {
            zbuf.fill(f32::INFINITY);
            hi_cov.fill(0.0);

            let (right, up, dir) = cfg.mode.cell_frame(grid, gx, gy);

            for tri in &tris {
                let part = &parts[tri.part_idx];
                let mut sx = [0.0_f32; 3];
                let mut sy = [0.0_f32; 3];
                let mut sd = [0.0_f32; 3];
                for k in 0..3 {
                    let rel = (tri.p[k] - center) * inv_radius;
                    let px = rel.dot(right);
                    let py = rel.dot(up);
                    let pz = rel.dot(dir);
                    sx[k] = (0.5 * px + 0.5) * hi_f;
                    sy[k] = (0.5 - 0.5 * py) * hi_f;
                    sd[k] = (0.5 - 0.5 * pz).clamp(0.0, 1.0);
                }

                // Signed 2D area in top-down screen space (`+X` right, `+Y` down):
                // CCW front-facing triangles in `(right, up)` have negative `area2`.
                let area2 = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
                if area2.abs() < 1e-6 {
                    continue;
                }
                let backfacing = area2 > 0.0;
                if backfacing && !part.double_sided {
                    continue;
                }
                let normal_sign = if backfacing { -1.0 } else { 1.0 };
                let inv_area2 = 1.0 / area2;

                let min_x = sx[0].min(sx[1]).min(sx[2]).floor().max(0.0) as usize;
                let max_x = (sx[0].max(sx[1]).max(sx[2]).ceil().max(0.0) as usize).min(hi);
                let min_y = sy[0].min(sy[1]).min(sy[2]).floor().max(0.0) as usize;
                let max_y = (sy[0].max(sy[1]).max(sy[2]).ceil().max(0.0) as usize).min(hi);
                if min_x >= max_x || min_y >= max_y {
                    continue;
                }

                for py in min_y..max_y {
                    let cy = py as f32 + 0.5;
                    for px in min_x..max_x {
                        let cx = px as f32 + 0.5;
                        let w0 =
                            ((sx[1] - cx) * (sy[2] - cy) - (sy[1] - cy) * (sx[2] - cx)) * inv_area2;
                        let w1 =
                            ((sx[2] - cx) * (sy[0] - cy) - (sy[2] - cy) * (sx[0] - cx)) * inv_area2;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                            continue;
                        }
                        let depth = (w0 * sd[0] + w1 * sd[1] + w2 * sd[2]).clamp(0.0, 1.0);
                        let idx = py * hi + px;
                        if depth >= zbuf[idx] {
                            continue;
                        }

                        let mut rgb = part.color;
                        if let Some(tex) = &part.albedo_map {
                            let uv = tri.uv[0] * w0 + tri.uv[1] * w1 + tri.uv[2] * w2;
                            let sample = sample_texture_bilinear(tex, uv);
                            if sample[3] < part.alpha_cutoff.max(1e-3) {
                                continue;
                            }
                            rgb = [rgb[0] * sample[0], rgb[1] * sample[1], rgb[2] * sample[2]];
                        }

                        let n_interp =
                            (tri.n[0] * w0 + tri.n[1] * w1 + tri.n[2] * w2) * normal_sign;
                        zbuf[idx] = depth;
                        hi_rgb[idx] = rgb;
                        hi_cov[idx] = 1.0;
                        hi_nrm[idx] = n_interp.try_normalize().unwrap_or(dir);
                    }
                }
            }

            // Box-downsample `ss × ss` subpixels into `tile × tile`.
            let ss_usize = ss as usize;
            let inv_samples = 1.0 / ((ss * ss) as f32);
            let t_usize = tile as usize;
            for ty in 0..t_usize {
                for tx in 0..t_usize {
                    let mut sum_cov = 0.0_f32;
                    let mut sum_rgb = [0.0_f32; 3];
                    let mut sum_nrm = Vec3::ZERO;
                    let mut sum_depth = 0.0_f32;
                    for sy_off in 0..ss_usize {
                        let row = (ty * ss_usize + sy_off) * hi + tx * ss_usize;
                        for sx_off in 0..ss_usize {
                            let h_idx = row + sx_off;
                            let c = hi_cov[h_idx];
                            if c > 0.0 {
                                sum_cov += c;
                                sum_rgb[0] += hi_rgb[h_idx][0];
                                sum_rgb[1] += hi_rgb[h_idx][1];
                                sum_rgb[2] += hi_rgb[h_idx][2];
                                sum_nrm += hi_nrm[h_idx];
                                sum_depth += zbuf[h_idx];
                            }
                        }
                    }
                    let dst = ty * t_usize + tx;
                    tile_alpha[dst] = (sum_cov * inv_samples).clamp(0.0, 1.0);
                    if sum_cov > 0.0 {
                        let inv_c = 1.0 / sum_cov;
                        tile_rgb[dst] =
                            [sum_rgb[0] * inv_c, sum_rgb[1] * inv_c, sum_rgb[2] * inv_c];
                        tile_nrm[dst] = (sum_nrm * inv_c).try_normalize().unwrap_or(Vec3::Y);
                        tile_depth[dst] = (sum_depth * inv_c).clamp(0.0, 1.0);
                        dilate_mask[dst] = true;
                    } else {
                        tile_rgb[dst] = [0.0; 3];
                        tile_nrm[dst] = Vec3::Y;
                        tile_depth[dst] = 0.5;
                        dilate_mask[dst] = false;
                    }
                }
            }

            // Dilate RGB, normal, and depth into empty neighbor texels while preserving `tile_alpha`.
            for _ in 0..cfg.dilate_texels {
                next_rgb.copy_from_slice(&tile_rgb);
                next_nrm.copy_from_slice(&tile_nrm);
                next_depth.copy_from_slice(&tile_depth);
                next_mask.copy_from_slice(&dilate_mask);
                for ty in 0..t_usize {
                    for tx in 0..t_usize {
                        let i = ty * t_usize + tx;
                        if dilate_mask[i] {
                            continue;
                        }
                        let mut count = 0.0_f32;
                        let mut acc_rgb = [0.0_f32; 3];
                        let mut acc_nrm = Vec3::ZERO;
                        let mut acc_d = 0.0_f32;
                        let y0 = ty.saturating_sub(1);
                        let y1 = (ty + 1).min(t_usize - 1);
                        let x0 = tx.saturating_sub(1);
                        let x1 = (tx + 1).min(t_usize - 1);
                        for ny in y0..=y1 {
                            for nx in x0..=x1 {
                                let ni = ny * t_usize + nx;
                                if dilate_mask[ni] {
                                    count += 1.0;
                                    acc_rgb[0] += tile_rgb[ni][0];
                                    acc_rgb[1] += tile_rgb[ni][1];
                                    acc_rgb[2] += tile_rgb[ni][2];
                                    acc_nrm += tile_nrm[ni];
                                    acc_d += tile_depth[ni];
                                }
                            }
                        }
                        if count > 0.0 {
                            let inv = 1.0 / count;
                            next_rgb[i] = [acc_rgb[0] * inv, acc_rgb[1] * inv, acc_rgb[2] * inv];
                            next_nrm[i] = (acc_nrm * inv).try_normalize().unwrap_or(Vec3::Y);
                            next_depth[i] = (acc_d * inv).clamp(0.0, 1.0);
                            next_mask[i] = true;
                        }
                    }
                }
                tile_rgb.copy_from_slice(&next_rgb);
                tile_nrm.copy_from_slice(&next_nrm);
                tile_depth.copy_from_slice(&next_depth);
                dilate_mask.copy_from_slice(&next_mask);
            }

            // Scatter tile into the square atlas textures.
            let base_x = (gx * tile) as usize;
            let base_y = (gy * tile) as usize;
            let stride = atlas_dim as usize;
            for ty in 0..t_usize {
                for tx in 0..t_usize {
                    let src = ty * t_usize + tx;
                    let dst = ((base_y + ty) * stride + (base_x + tx)) * 4;
                    let srgb = linear_to_srgb(tile_rgb[src]);
                    albedo_rgba[dst] = quantize_unorm8(srgb[0]);
                    albedo_rgba[dst + 1] = quantize_unorm8(srgb[1]);
                    albedo_rgba[dst + 2] = quantize_unorm8(srgb[2]);
                    albedo_rgba[dst + 3] = quantize_unorm8(tile_alpha[src]);

                    let n = tile_nrm[src];
                    normal_depth_rgba[dst] = quantize_unorm8(0.5 * n.x + 0.5);
                    normal_depth_rgba[dst + 1] = quantize_unorm8(0.5 * n.y + 0.5);
                    normal_depth_rgba[dst + 2] = quantize_unorm8(0.5 * n.z + 0.5);
                    normal_depth_rgba[dst + 3] = quantize_unorm8(tile_depth[src]);
                }
            }
        }
    }

    let albedo_alpha = Texture2D::from_rgba8(atlas_dim, atlas_dim, albedo_rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
        .with_generate_mipmaps(false);
    let normal_depth = Texture2D::from_linear_rgba8(atlas_dim, atlas_dim, normal_depth_rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
        .with_generate_mipmaps(false);
    ImpostorAtlas {
        albedo_alpha,
        normal_depth,
        mode: cfg.mode,
        grid_size: grid,
        tile_size: tile,
        center,
        radius,
    }
}

fn collect_triangles_and_sphere(parts: &[ImpostorBakePart]) -> (Vec<WorldTri>, Vec3, f32) {
    let mut tris = Vec::new();
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);

    for (part_idx, part) in parts.iter().enumerate() {
        let mat: Mat4 = part.transform.local_matrix();
        let inv_t = mat.inverse().transpose();
        let verts = &part.mesh.vertices;
        for idx in part.mesh.indices.as_chunks::<3>().0 {
            let (Some(v0), Some(v1), Some(v2)) = (
                verts.get(idx[0] as usize),
                verts.get(idx[1] as usize),
                verts.get(idx[2] as usize),
            ) else {
                continue;
            };
            let p = [v0, v1, v2].map(|v| mat.transform_point3(Vec3::from(v.pos)));
            if !p.iter().all(|pt| pt.is_finite()) {
                continue;
            }
            for &pt in &p {
                bmin = bmin.min(pt);
                bmax = bmax.max(pt);
            }
            let face_n = (p[1] - p[0])
                .cross(p[2] - p[0])
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let n = [v0, v1, v2].map(|v| {
                inv_t
                    .transform_vector3(Vec3::from(v.normal))
                    .try_normalize()
                    .unwrap_or(face_n)
            });
            let uv = [v0, v1, v2].map(|v| Vec2::from(v.uv));
            tris.push(WorldTri { p, n, uv, part_idx });
        }
    }

    if !bmin.is_finite() || !bmax.is_finite() {
        return (Vec::new(), Vec3::ZERO, 1.0);
    }
    let center = 0.5 * (bmin + bmax);
    let mut max_r2 = 0.0_f32;
    for tri in &tris {
        for &pt in &tri.p {
            max_r2 = max_r2.max(pt.distance_squared(center));
        }
    }
    let radius = clamp_finite(max_r2.sqrt() * 1.03, 1e-3, 1e5, 1.0);
    (tris, center, radius)
}

fn sample_texture_bilinear(tex: &Texture2D, uv: Vec2) -> [f32; 4] {
    let w = tex.width().max(1);
    let h = tex.height().max(1);
    let pixels = tex.rgba();
    if pixels.len() < (w * h * 4) as usize {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let u = if uv.x.is_finite() {
        uv.x.rem_euclid(1.0)
    } else {
        0.0
    };
    let v = if uv.y.is_finite() {
        uv.y.rem_euclid(1.0)
    } else {
        0.0
    };
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let fetch = |ix: i32, iy: i32| -> [f32; 4] {
        let cx = ix.rem_euclid(w as i32) as u32;
        let cy = iy.rem_euclid(h as i32) as u32;
        let i = ((cy * w + cx) * 4) as usize;
        let mut rgba = [
            f32::from(pixels[i]) / 255.0,
            f32::from(pixels[i + 1]) / 255.0,
            f32::from(pixels[i + 2]) / 255.0,
            f32::from(pixels[i + 3]) / 255.0,
        ];
        if tex.srgb() {
            let lin = crate::color::srgb_to_linear([rgba[0], rgba[1], rgba[2]]);
            rgba[0] = lin[0];
            rgba[1] = lin[1];
            rgba[2] = lin[2];
        }
        rgba
    };

    let c00 = fetch(x0, y0);
    let c10 = fetch(x0 + 1, y0);
    let c01 = fetch(x0, y0 + 1);
    let c11 = fetch(x0 + 1, y0 + 1);
    let mut out = [0.0_f32; 4];
    for k in 0..4 {
        let top = c00[k] + (c10[k] - c00[k]) * tx;
        let bot = c01[k] + (c11[k] - c01[k]) * tx;
        out[k] = top + (bot - top) * ty;
    }
    out
}

#[inline]
fn quantize_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}
