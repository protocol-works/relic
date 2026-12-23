//! Deterministic procedural `256 × 256` PBR textures for the `dynamic-bounce` vault showcase:
//! kiln-fired terracotta red brick, embossed burnished gold relief, glazed deep teal ceramic tile,
//! veined white Carrara marble, and honed travertine floor stone.

use std::f32::consts::TAU;

use relic_core::Texture2D;
use relic_core::glam::Vec3;
use relic_core::math::hash;

const SIDE: u32 = 256;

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
        let scale = cells as f32 / SIDE as f32;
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

fn normal_map_from_height(height: &[f32], strength: f32) -> Texture2D {
    let side = SIDE as i64;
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
            rgba.push(255);
        }
    }
    Texture2D::from_linear_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Running-bond kiln-fired terracotta red brick `(albedo, normal, roughness)`.
pub(super) fn terracotta_brick_textures() -> (Texture2D, Texture2D, Texture2D) {
    let course_h = SIDE / 8;
    let brick_w = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        let row = (y / course_h) as i32;
        let stagger = if row % 2 == 0 { 0 } else { brick_w / 2 };
        let ly = (y % course_h) as f32 + 0.5;
        for x in 0..SIDE {
            let sx = (x + stagger) % SIDE;
            let col = (sx / brick_w) as i32;
            let lx = (sx % brick_w) as f32 + 0.5;
            let joint = lx
                .min(brick_w as f32 - lx)
                .min(ly.min(course_h as f32 - ly))
                - 1.9;
            let brick_id = col + row * 13;

            let clay_grain = fbm(x, y, 14, 3, 31);
            let kiln_blotch = fbm(x, y, 4, 2, 73);
            let bevel = (joint / 3.4).clamp(0.0, 1.0);
            let h = if joint <= 0.0 {
                0.08
            } else {
                0.10 + bevel * (2.0 - bevel) * (0.58 + clay_grain * 0.24 + kiln_blotch * 0.14)
            };
            height.push(h);

            let variation = 0.86 + hash(brick_id, 19) * 0.26;
            let warmth = hash(brick_id, 53) * 18.0;
            let brick_rgb = [
                (214.0 + warmth) * variation * (0.88 + clay_grain * 0.22),
                (56.0 + warmth * 0.45) * variation * (0.85 + kiln_blotch * 0.26),
                (28.0 + warmth * 0.15) * variation * (0.84 + clay_grain * 0.20),
            ];
            let mortar = [86.0, 62.0, 52.0];
            let mix_t = ((joint + 0.6) / 2.4).clamp(0.0, 1.0);
            for (b, m) in brick_rgb.into_iter().zip(mortar) {
                albedo.push((m + (b - m) * mix_t).round().clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            let rough = (0.62 + (1.0 - mix_t) * 0.26 + clay_grain * 0.16).clamp(0.45, 0.96);
            let r_byte = (rough * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 5.2),
        Texture2D::from_linear_rgba8(SIDE, SIDE, roughness).with_anisotropy(8),
    )
}

/// Embossed Classical burnished gold relief `(albedo, normal, roughness)`.
pub(super) fn burnished_gold_relief_textures() -> (Texture2D, Texture2D, Texture2D) {
    let inv = 1.0 / (SIDE as f32);
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        let v = (y as f32 + 0.5) * inv;
        let cy = v * 2.0 - 1.0;
        for x in 0..SIDE {
            let u = (x as f32 + 0.5) * inv;
            let cx = u * 2.0 - 1.0;
            let r = (cx * cx + cy * cy).sqrt();
            let angle = cy.atan2(cx);

            let border = cx.abs().max(cy.abs());
            let frame_moulding =
                ((border - 0.84) * 18.0).sin().abs() * usize::from(border > 0.82) as f32;
            let flutes = (u * TAU * 8.0).cos() * 0.5 + 0.5;
            let rosette_rays =
                ((angle * 16.0).cos() * 0.5 + 0.5) * (1.0 - (r / 0.72).clamp(0.0, 1.0));
            let concentric = ((r * 22.0).cos() * 0.5 + 0.5) * usize::from(r < 0.76) as f32;
            let patina = fbm(x, y, 10, 3, 109);

            let relief = if r < 0.74 {
                0.28 + rosette_rays * 0.42 + concentric * 0.22 + patina * 0.08
            } else {
                0.22 + flutes * 0.34 + frame_moulding * 0.30 + patina * 0.10
            };
            let h = relief.clamp(0.05, 1.0);
            height.push(h);

            let crest = ((h - 0.25) / 0.65).clamp(0.0, 1.0);
            let gold_hi = [250.0, 204.0, 84.0];
            let gold_lo = [176.0, 120.0, 34.0];
            for (hi, lo) in gold_hi.into_iter().zip(gold_lo) {
                let c = (lo + (hi - lo) * crest) * (0.92 + patina * 0.14);
                albedo.push(c.round().clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            // Raised relief crests are burnished smooth; recessed background holds satin patina.
            let rough = (0.44 - crest * 0.24 + patina * 0.08).clamp(0.16, 0.56);
            let r_byte = (rough * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 6.4),
        Texture2D::from_linear_rgba8(SIDE, SIDE, roughness).with_anisotropy(8),
    )
}

/// Hand-glazed beveled deep teal ceramic tiles `(albedo, normal, roughness)`.
pub(super) fn deep_teal_ceramic_textures() -> (Texture2D, Texture2D, Texture2D) {
    let tile = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        let row = (y / tile) as i32;
        let ly = (y % tile) as f32 + 0.5;
        for x in 0..SIDE {
            let col = (x / tile) as i32;
            let lx = (x % tile) as f32 + 0.5;
            let edge = lx.min(tile as f32 - lx).min(ly.min(tile as f32 - ly)) - 1.6;
            let tile_id = col + row * 9;

            let ripple = fbm(x, y, 8, 3, 151);
            let crown = (edge / 7.5).clamp(0.0, 1.0);
            let pillow = crown * (2.0 - crown);
            let h = if edge <= 0.0 {
                0.06
            } else {
                0.14 + pillow * 0.72 + ripple * 0.08
            };
            height.push(h);

            let tone = 0.88 + hash(tile_id, 67) * 0.24;
            // Kiln glaze pools slightly deeper emerald at the beveled rim and brighter turquoise at center.
            let glaze_center = [24.0, 198.0, 186.0];
            let glaze_rim = [10.0, 132.0, 136.0];
            let grout = [24.0, 34.0, 38.0];
            let grout_t = ((edge + 0.4) / 1.8).clamp(0.0, 1.0);
            for i in 0..3 {
                let glaze = (glaze_rim[i] + (glaze_center[i] - glaze_rim[i]) * pillow)
                    * tone
                    * (0.90 + ripple * 0.18);
                let c = grout[i] + (glaze - grout[i]) * grout_t;
                albedo.push(c.round().clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            let rough = if edge <= 0.2 {
                0.84
            } else {
                (0.16 + (1.0 - pillow) * 0.10 + ripple * 0.06).clamp(0.12, 0.36)
            };
            let r_byte = (rough * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 4.8),
        Texture2D::from_linear_rgba8(SIDE, SIDE, roughness).with_anisotropy(8),
    )
}

/// Veined white Carrara marble for the barrel vault ceiling, ribs, and central sculpture pedestals.
pub(super) fn white_marble_textures() -> (Texture2D, Texture2D) {
    let inv = 1.0 / (SIDE as f32);
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        let v = y as f32 * inv;
        for x in 0..SIDE {
            let u = x as f32 * inv;
            let warp1 = fbm(x, y, 4, 4, 211);
            let warp2 = fbm(x, y, 8, 3, 257);
            let vein_phase = (u * 2.0 + v * 1.0 + warp1 * 1.9 + warp2 * 0.55) * TAU;
            let primary_vein = (1.0 - vein_phase.sin().abs()).powi(7);
            let secondary_vein =
                (1.0 - (vein_phase * 2.0 + warp2 * 3.0).cos().abs()).powi(10) * 0.55;
            let vein = (primary_vein + secondary_vein).clamp(0.0, 1.0);

            let h = 0.72 - vein * 0.14 + warp2 * 0.06;
            height.push(h);

            let base_white = [243.0, 241.0, 237.0];
            let vein_grey = [166.0, 170.0, 178.0];
            for (w, g) in base_white.into_iter().zip(vein_grey) {
                let c = (w + (g - w) * (vein * 0.68)) * (0.96 + warp2 * 0.06);
                albedo.push(c.round().clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 1.9),
    )
}

/// Honed pale limestone & basalt-jointed vault corridor floor `(albedo, normal, roughness)`.
pub(super) fn vault_floor_stone_textures() -> (Texture2D, Texture2D, Texture2D) {
    let slab = SIDE / 4;
    let mut albedo = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut roughness = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    let mut height = Vec::with_capacity((SIDE * SIDE) as usize);

    for y in 0..SIDE {
        let row = (y / slab) as i32;
        let stagger = if row % 2 == 0 { 0 } else { slab / 2 };
        let ly = (y % slab) as f32 + 0.5;
        for x in 0..SIDE {
            let sx = (x + stagger) % SIDE;
            let col = (sx / slab) as i32;
            let lx = (sx % slab) as f32 + 0.5;
            let joint = lx.min(slab as f32 - lx).min(ly.min(slab as f32 - ly)) - 1.5;
            let id = col + row * 7;

            let grain = fbm(x, y, 10, 3, 307);
            let bevel = (joint / 3.0).clamp(0.0, 1.0);
            let h = 0.12 + bevel * (0.58 + grain * 0.22);
            height.push(h);

            let tone = 0.90 + hash(id, 89) * 0.18;
            let stone = [168.0, 165.0, 160.0].map(|c| c * tone * (0.90 + grain * 0.18));
            let seam = [46.0, 48.0, 52.0];
            let mix_t = ((joint + 0.4) / 2.0).clamp(0.0, 1.0);
            for (s, m) in stone.into_iter().zip(seam) {
                albedo.push((m + (s - m) * mix_t).round().clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            let rough = (0.44 + (1.0 - mix_t) * 0.36 + grain * 0.14).clamp(0.32, 0.92);
            let r_byte = (rough * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(SIDE, SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(&height, 3.6),
        Texture2D::from_linear_rgba8(SIDE, SIDE, roughness).with_anisotropy(8),
    )
}
