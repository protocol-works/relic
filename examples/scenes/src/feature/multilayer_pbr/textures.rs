//! Procedural height-mapped cobblestone, craggy granite rock, dressed ashlar masonry, hammered
//! bronze, and mineral micro-grain [`Texture2D`] generators for `multilayer-pbr`.

use std::f32::consts::TAU;

use relic_core::Texture2D;
use relic_core::glam::Vec3;
use relic_core::math::hash;

/// Resolution in texels per side of each generated tiling texture.
pub(super) const TEX_SIDE: u32 = 256;

fn value_noise(x: f32, y: f32, period: i32, seed: i32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let corner = |dx: i32, dy: i32| {
        let cx = (ix + dx).rem_euclid(period);
        let cy = (iy + dy).rem_euclid(period);
        hash(cx + cy * period, seed)
    };
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
    let bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
    top + (bottom - top) * sy
}

fn fbm(x: u32, y: u32, base: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut total) = (0.0, 1.0, 0.0);
    for octave in 0..octaves {
        let cells = base << octave;
        let scale = cells as f32 / TEX_SIDE as f32;
        sum += value_noise(
            x as f32 * scale,
            y as f32 * scale,
            cells,
            seed + octave as i32,
        ) * weight;
        total += weight;
        weight *= 0.5;
    }
    sum / total
}

fn normal_map_with_height(height: &[f32], strength: f32) -> Texture2D {
    let side = TEX_SIDE as i64;
    let at = |x: i64, y: i64| height[(y.rem_euclid(side) * side + x.rem_euclid(side)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..side {
        for x in 0..side {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                rgba.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push((at(x, y).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Texture2D::from_linear_rgba8(TEX_SIDE, TEX_SIDE, rgba).with_anisotropy(8)
}

fn bevel_profile(to_joint: f32, bevel: f32) -> f32 {
    let t = (to_joint / bevel).clamp(0.0, 1.0);
    t * (2.0 - t)
}

/// Procedural `6 × 6` staggered river-cobblestone pavers with recessed mortar channels and broad
/// drainage basins encoded in normal-map alpha (`height`), paired with sRGB stone albedo and
/// spatially varying roughness.
pub(super) fn cobblestone_courtyard_maps() -> (Texture2D, Texture2D, Texture2D) {
    let cells = 6_i32;
    let cell_px = TEX_SIDE as f32 / cells as f32;
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);

    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let row_f = (y as f32 + 0.5) / cell_px;
            let row = row_f.floor() as i32;
            let stagger = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
            let col_f = (x as f32 + 0.5) / cell_px + stagger;
            let col = col_f.floor() as i32;
            let (lx, ly) = ((col_f - col as f32) - 0.5, (row_f - row as f32) - 0.5);

            let id = col.rem_euclid(cells) + row.rem_euclid(cells) * cells;
            let jx = (hash(id, 3) - 0.5) * 0.14;
            let jy = (hash(id, 7) - 0.5) * 0.14;
            let rx = 0.43 + (hash(id, 11) - 0.5) * 0.06;
            let ry = 0.42 + (hash(id, 13) - 0.5) * 0.06;
            let dx = (lx - jx) / rx;
            let dy = (ly - jy) / ry;
            let r4 = (dx * dx * dx * dx + dy * dy * dy * dy).sqrt();
            let edge = ((1.0 - r4) * 2.9).clamp(0.0, 1.0);
            let dome = edge * (2.0 - edge);

            let basin = fbm(x, y, 2, 3, 73);
            let micro = fbm(x, y, 24, 3, 29) * 0.14;
            let cobble_sink = if hash(id, 19) < 0.30 { 0.22 } else { 0.0 };
            let crown = (0.44 + basin * 0.54 - cobble_sink + micro).clamp(0.18, 0.99);
            let h = (0.04 + dome * (crown - 0.04)).clamp(0.03, 0.99);
            height.push(h);

            let tone = 0.76 + hash(id, 23) * 0.38;
            let warm_bias = hash(id, 31);
            let speckle = 0.85 + fbm(x, y, 32, 2, 37) * 0.30;
            let base_rgb = [
                (114.0 + warm_bias * 28.0) * tone * speckle,
                (108.0 + warm_bias * 16.0) * tone * speckle,
                (101.0 + (1.0 - warm_bias) * 20.0) * tone * speckle,
            ];
            let mortar_rgb = [48.0, 44.0, 39.0];
            let mix_t = ((h - 0.04) * 4.4).clamp(0.0, 1.0);
            for (s, m) in base_rgb.into_iter().zip(mortar_rgb) {
                albedo.push((m + (s - m) * mix_t).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            let rough_val =
                (0.56 + (1.0 - mix_t) * 0.30 + (h - 0.50).max(0.0) * 0.26 + micro * 0.28)
                    .clamp(0.32, 0.98);
            let r_byte = (rough_val * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_map_with_height(&height, 6.4),
        Texture2D::from_linear_rgba8(TEX_SIDE, TEX_SIDE, roughness).with_anisotropy(8),
    )
}

/// Organic fractured granite rock albedo & height-normal relief (`normal.a`) for boulders and
/// curved stone columns without rectangular brick seams.
pub(super) fn granite_rock_maps() -> (Texture2D, Texture2D) {
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);

    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let macro_f = fbm(x, y, 4, 4, 91);
            let ridge = 1.0 - (fbm(x, y, 8, 3, 107) * 2.0 - 1.0).abs();
            let grain = fbm(x, y, 32, 2, 113);
            let h = (macro_f * 0.62 + ridge * ridge * 0.30 + grain * 0.12).clamp(0.04, 0.98);
            height.push(h);

            let shade = 0.62 + h * 0.46 + (grain - 0.5) * 0.18;
            let rgb = [118.0 * shade, 114.0 * shade, 106.0 * shade];
            for ch in rgb {
                albedo.push(ch.clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }

    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_map_with_height(&height, 5.2),
    )
}

/// Dressed ashlar masonry blocks & carved relief cavities (`normal.a` height) for courtyard
/// plinths, square piers, parapets, and lintels.
pub(super) fn ashlar_masonry_maps() -> (Texture2D, Texture2D) {
    let courses = 4.0_f32;
    let side_f = TEX_SIDE as f32;
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);

    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let (u, v) = ((x as f32 + 0.5) / side_f, (y as f32 + 0.5) / side_f);
            let row = (v * courses).floor();
            let along = u * 2.0 + if row as i32 % 2 == 0 { 0.0 } else { 0.5 };
            let col = along.floor() as i32 % 2;
            let (a, c) = (along.fract(), (v * courses).fract());
            let to_joint =
                (a.min(1.0 - a) * side_f / 2.0).min(c.min(1.0 - c) * side_f / courses) - 2.4;
            let pitting = fbm(x, y, 16, 3, 41) * 0.28;
            let h = if to_joint <= 0.0 {
                0.04
            } else {
                (0.05 + bevel_profile(to_joint, 4.5) * (0.68 + pitting)).clamp(0.04, 0.98)
            };
            height.push(h);

            let id = col * 11 + row as i32;
            let tone = 0.80 + hash(id, 43) * 0.30;
            let stone = [134.0, 127.0, 117.0].map(|ch| ch * tone * (0.86 + pitting * 0.65));
            let mortar = [68.0, 64.0, 58.0];
            let mix_t = ((h - 0.04) * 4.2).clamp(0.0, 1.0);
            for (s, m) in stone.into_iter().zip(mortar) {
                albedo.push((m + (s - m) * mix_t).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }

    (
        Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo).with_anisotropy(8),
        normal_map_with_height(&height, 5.4),
    )
}

/// Hammered bronze & fine astrolabe meridian grooves (`normal.a` height) so cavity verdigris
/// patina settles organically into weathered pits and engraved rings.
pub(super) fn engraved_metal_normal_height() -> Texture2D {
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);
    for y in 0..TEX_SIDE {
        let v = (y as f32 + 0.5) / TEX_SIDE as f32;
        for x in 0..TEX_SIDE {
            let u = (x as f32 + 0.5) / TEX_SIDE as f32;
            let fine_ticks =
                ((u * 24.0 * TAU).cos() * 0.14 + (v * 8.0 * TAU).cos() * 0.12).min(0.0);
            let hammered = fbm(x, y, 12, 4, 83) * 0.58;
            height.push((0.36 + hammered + fine_ticks).clamp(0.05, 0.97));
        }
    }
    normal_map_with_height(&height, 3.6)
}

/// Non-repeating high-frequency mineral grain packed into `DetailMap` format (`R` = albedo,
/// `GB` = tangent micro-normal).
pub(super) fn mineral_grain_detail() -> Texture2D {
    let mut albedo = Vec::with_capacity((TEX_SIDE * TEX_SIDE * 4) as usize);
    let mut height = Vec::with_capacity((TEX_SIDE * TEX_SIDE) as usize);
    for y in 0..TEX_SIDE {
        for x in 0..TEX_SIDE {
            let broad = fbm(x, y, 8, 2, 53) - 0.5;
            let fine = fbm(x, y, 64, 2, 59) - 0.5;
            let grey = (128.0 + broad * 92.0 + fine * 64.0).clamp(0.0, 255.0) as u8;
            albedo.extend_from_slice(&[grey, grey, grey, 255]);
            height.push(fbm(x, y, 32, 3, 61));
        }
    }
    let albedo_tex = Texture2D::from_rgba8(TEX_SIDE, TEX_SIDE, albedo);
    let normal_tex = normal_map_with_height(&height, 2.6);
    Texture2D::pack_detail_map(&albedo_tex, &normal_tex).map_or_else(
        || Texture2D::solid_rgba8([128, 128, 128, 255], false),
        |tex| tex.with_anisotropy(8),
    )
}
