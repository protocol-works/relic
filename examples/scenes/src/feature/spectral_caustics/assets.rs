//! Procedural stone/mosaic PBR textures and custom refractive optical meshes (5-plane triangular
//! prism & symmetric biconvex spherical-cap lens) for [`super::SpectralCausticsAtelier`].

use std::f32::consts::TAU;

use relic_core::glam::Vec3;
use relic_core::math::hash;
use relic_core::{Geometry, MeshData, Texture2D, TextureFilter, TextureWrap, Vertex};

const TEX_SIDE: usize = 256;

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        hash(
            (ix + dx).rem_euclid(period) + (iy + dy).rem_euclid(period) * period,
            seed,
        )
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bot = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bot - top) * sy
}

fn fbm2(px: usize, py: usize, base_cells: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut norm) = (0.0_f32, 1.0_f32, 0.0_f32);
    for oct in 0..octaves {
        let cells = base_cells << oct;
        let scale = cells as f32 / TEX_SIDE as f32;
        sum += value_noise(
            px as f32 * scale,
            py as f32 * scale,
            cells,
            seed + oct as i32,
        ) * weight;
        norm += weight;
        weight *= 0.5;
    }
    sum / norm.max(1e-6)
}

fn make_albedo_and_normal(
    albedo: Vec<u8>,
    height: &[f32],
    strength: f32,
) -> (Texture2D, Texture2D) {
    let n = TEX_SIDE;
    let mut normal = vec![0_u8; n * n * 4];
    for y in 0..n {
        let (ym, yp) = ((y + n - 1) % n, (y + 1) % n);
        for x in 0..n {
            let (xm, xp) = ((x + n - 1) % n, (x + 1) % n);
            let dx = (height[y * n + xp] - height[y * n + xm]) * strength;
            let dy = (height[yp * n + x] - height[ym * n + x]) * strength;
            let v = Vec3::new(-dx, -dy, 1.0).normalize();
            let i = (y * n + x) * 4;
            normal[i] = ((v.x * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 1] = ((v.y * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 2] = ((v.z * 0.5 + 0.5) * 255.0).round() as u8;
            normal[i + 3] = 255;
        }
    }
    let wrap = |tex: Texture2D| {
        tex.with_wrap(TextureWrap::Repeat)
            .with_filter(TextureFilter::Linear)
            .with_anisotropy(8)
    };
    (
        wrap(Texture2D::from_rgba8(n as u32, n as u32, albedo)),
        wrap(Texture2D::from_linear_rgba8(n as u32, n as u32, normal)),
    )
}

/// Warm honey-ochre Roman travertine ashlar masonry `(albedo, normal)`.
pub(super) fn build_travertine_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    let (rows, cols) = (6_usize, 3_usize);
    let (row_h, col_w) = (TEX_SIDE / rows, TEX_SIDE / cols);

    for y in 0..TEX_SIDE {
        let (row, ly) = (y / row_h, y % row_h);
        let stagger = if (row & 1) == 1 { col_w / 2 } else { 0 };
        for x in 0..TEX_SIDE {
            let sx = (x + stagger) % TEX_SIDE;
            let (col, lx) = (sx / col_w, sx % col_w);
            let seam = ly < 2 || lx < 2;
            let strata = fbm2(x / 3, y, 12, 3, 19);
            let pores = fbm2(x, y, 32, 2, 47);
            let block_var = hash((row * cols + col) as i32, 83);

            height[y * TEX_SIDE + x] = if seam {
                0.16 + pores * 0.08
            } else {
                (0.56 + strata * 0.24 - (pores - 0.58).max(0.0) * 0.35).clamp(0.0, 1.0)
            };
            let tone = if seam {
                0.54 + pores * 0.08
            } else {
                0.82 + block_var * 0.13 + (strata - 0.5) * 0.18 - (pores - 0.62).max(0.0) * 0.18
            };
            let idx = (y * TEX_SIDE + x) * 4;
            albedo[idx] = (204.0 * tone).clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = (182.0 * tone).clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = (148.0 * tone).clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }
    make_albedo_and_normal(albedo, &height, 3.4)
}

/// Creamy veined Carrara marble `(albedo, normal)` tuned so bright HDR rainbow caustics and
/// refractive penumbras exhibit rich chromatic separation without blowing out.
pub(super) fn build_carrara_marble_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    for y in 0..TEX_SIDE {
        let v = y as f32 / TEX_SIDE as f32;
        for x in 0..TEX_SIDE {
            let u = x as f32 / TEX_SIDE as f32;
            let warp = fbm2(x, y, 4, 4, 131);
            let fine = fbm2(x, y, 16, 3, 173);
            let vein =
                (1.0 - ((u * 2.0 + v * 1.5 + warp * 2.6) * TAU).sin().abs()).powf(7.0) * 0.42;
            let seam = (x % 128 < 2) || (y % 128 < 2);
            height[y * TEX_SIDE + x] = if seam {
                0.28
            } else {
                0.62 + fine * 0.14 - vein * 0.12
            };
            let base = if seam {
                0.64
            } else {
                0.86 - vein * 0.30 + (fine - 0.5) * 0.05
            };
            let idx = (y * TEX_SIDE + x) * 4;
            albedo[idx] = (base * 232.0).clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = (base * 228.0).clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = ((base + vein * 0.05) * 222.0).clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }
    make_albedo_and_normal(albedo, &height, 2.1)
}

/// Deep Mediterranean emerald-cobalt bath mosaic tesserae `(albedo, normal)` giving high contrast
/// behind golden-white and rainbow Gerstner caustic webs.
pub(super) fn build_mosaic_tile_textures() -> (Texture2D, Texture2D) {
    let mut albedo = vec![0_u8; TEX_SIDE * TEX_SIDE * 4];
    let mut height = vec![0.5_f32; TEX_SIDE * TEX_SIDE];
    let cell = 16_usize;
    for y in 0..TEX_SIDE {
        let (ty, ly) = (y / cell, y % cell);
        for x in 0..TEX_SIDE {
            let (tx, lx) = (x / cell, x % cell);
            let grout = lx < 2 || ly < 2;
            let h_var = hash((tx + ty * 16) as i32, 211);
            let glaze = fbm2(x, y, 16, 2, 239);
            height[y * TEX_SIDE + x] = if grout { 0.16 } else { 0.64 + glaze * 0.18 };
            let rgb = if grout {
                [72.0, 96.0, 98.0]
            } else if ((tx + ty) & 1) == 0 {
                let s = 0.86 + h_var * 0.18;
                [86.0 * s, 152.0 * s, 156.0 * s]
            } else {
                let s = 0.84 + h_var * 0.18;
                [64.0 * s, 128.0 * s, 138.0 * s]
            };
            let idx = (y * TEX_SIDE + x) * 4;
            albedo[idx] = rgb[0].clamp(0.0, 255.0) as u8;
            albedo[idx + 1] = rgb[1].clamp(0.0, 255.0) as u8;
            albedo[idx + 2] = rgb[2].clamp(0.0, 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }
    make_albedo_and_normal(albedo, &height, 3.6)
}

/// Exact 5-plane triangular wedge prism mesh matching [`relic_core::CausticEmitterShape::Prism`].
pub(super) fn prism_wedge_geometry(hx: f32, hy: f32, hz: f32) -> Geometry {
    fn push_poly(verts: &mut Vec<Vertex>, indices: &mut Vec<u16>, pts: &[Vec3], n: Vec3) {
        let base = verts.len() as u16;
        let na = n.normalize().to_array();
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (p, uv) in pts.iter().zip(uvs.iter()) {
            verts.push(Vertex::new(p.to_array(), na, *uv));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
        if pts.len() == 4 {
            indices.extend_from_slice(&[base, base + 2, base + 3]);
        }
    }
    let (mut verts, mut indices) = (Vec::with_capacity(20), Vec::with_capacity(24));
    let (bl_f, br_f, ap_f) = (
        Vec3::new(-hx, -hy, hz),
        Vec3::new(hx, -hy, hz),
        Vec3::new(0.0, hy, hz),
    );
    let (bl_b, br_b, ap_b) = (
        Vec3::new(-hx, -hy, -hz),
        Vec3::new(hx, -hy, -hz),
        Vec3::new(0.0, hy, -hz),
    );
    push_poly(
        &mut verts,
        &mut indices,
        &[bl_b, br_b, br_f, bl_f],
        Vec3::NEG_Y,
    );
    push_poly(
        &mut verts,
        &mut indices,
        &[bl_f, ap_f, ap_b, bl_b],
        Vec3::new(-2.0 * hy, hx, 0.0),
    );
    push_poly(
        &mut verts,
        &mut indices,
        &[br_b, ap_b, ap_f, br_f],
        Vec3::new(2.0 * hy, hx, 0.0),
    );
    push_poly(&mut verts, &mut indices, &[bl_f, br_f, ap_f], Vec3::Z);
    push_poly(&mut verts, &mut indices, &[br_b, bl_b, ap_b], Vec3::NEG_Z);
    Geometry::custom(MeshData::new(verts, indices))
}

/// Symmetric biconvex spherical-cap optical lens mesh matching
/// [`relic_core::CausticEmitterShape::BiconvexLens`] (`+Y` optical axis).
pub(super) fn biconvex_lens_geometry(
    aperture_r: f32,
    thickness: f32,
    curvature_r: f32,
) -> Geometry {
    let (rings, segs) = (10_usize, 32_usize);
    let r_c = curvature_r.max(aperture_r * 1.05);
    let center_offset = r_c - 0.5 * thickness;
    let edge_y =
        (((r_c * r_c - aperture_r * aperture_r).max(0.0)).sqrt() - center_offset).max(0.01);
    let (mut verts, mut indices) = (Vec::new(), Vec::new());

    for sign in [1.0_f32, -1.0_f32] {
        let base_idx = verts.len() as u16;
        verts.push(Vertex::new(
            [0.0, sign * 0.5 * thickness, 0.0],
            [0.0, sign, 0.0],
            [0.5, 0.5],
        ));
        for r_i in 1..=rings {
            let rho = (r_i as f32 / rings as f32) * aperture_r;
            let cap_y = (((r_c * r_c - rho * rho).max(0.0)).sqrt() - center_offset).max(edge_y);
            for s_i in 0..segs {
                let (sa, ca) = ((s_i as f32 / segs as f32) * TAU).sin_cos();
                let pos = Vec3::new(ca * rho, sign * cap_y, sa * rho);
                let nrm = (pos - Vec3::new(0.0, -sign * center_offset, 0.0)).normalize();
                verts.push(Vertex::new(
                    pos.to_array(),
                    nrm.to_array(),
                    [0.5 + 0.5 * ca, 0.5 + 0.5 * sa],
                ));
            }
        }
        for s_i in 0..segs {
            let (i1, i2) = (
                base_idx + 1 + s_i as u16,
                base_idx + 1 + ((s_i + 1) % segs) as u16,
            );
            indices.extend_from_slice(&if sign > 0.0 {
                [base_idx, i2, i1]
            } else {
                [base_idx, i1, i2]
            });
        }
        for r_i in 1..rings {
            let ring0 = base_idx + 1 + ((r_i - 1) * segs) as u16;
            let ring1 = ring0 + segs as u16;
            for s_i in 0..segs {
                let n_s = ((s_i + 1) % segs) as u16;
                let (a0, a1, b0, b1) = (
                    ring0 + s_i as u16,
                    ring0 + n_s,
                    ring1 + s_i as u16,
                    ring1 + n_s,
                );
                if sign > 0.0 {
                    indices.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
                } else {
                    indices.extend_from_slice(&[a0, b1, a1, a0, b0, b1]);
                }
            }
        }
    }
    let rim_base = verts.len() as u16;
    for s_i in 0..segs {
        let (sa, ca) = ((s_i as f32 / segs as f32) * TAU).sin_cos();
        verts.push(Vertex::new(
            [ca * aperture_r, edge_y, sa * aperture_r],
            [ca, 0.0, sa],
            [0.0, 0.0],
        ));
        verts.push(Vertex::new(
            [ca * aperture_r, -edge_y, sa * aperture_r],
            [ca, 0.0, sa],
            [0.0, 1.0],
        ));
    }
    for s_i in 0..segs {
        let (t0, t1) = (
            rim_base + (s_i * 2) as u16,
            rim_base + (((s_i + 1) % segs) * 2) as u16,
        );
        indices.extend_from_slice(&[t0, t0 + 1, t1 + 1, t0, t1 + 1, t1]);
    }
    Geometry::custom(MeshData::new(verts, indices))
}
