//! Procedural PBR textures for the `lumen-reflections` architectural gallery: veined black
//! obsidian floor tiles with brushed-brass hairline inlays, anisotropic brushed brass, and
//! vertically fluted sunlit travertine limestone.

use relic_core::Texture2D;
use relic_core::glam::Vec3;
use relic_core::math::hash;

const FLOOR_SIDE: u32 = 256;
const MAT_SIDE: u32 = 128;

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

fn fbm(x: u32, y: u32, side: u32, base: i32, octaves: u32, seed: i32) -> f32 {
    let (mut sum, mut weight, mut total) = (0.0, 1.0, 0.0);
    for octave in 0..octaves {
        let cells = base << octave;
        let scale = cells as f32 / side as f32;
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

fn normal_map_from_height(side: u32, height: &[f32], strength: f32) -> Texture2D {
    let n_side = side as i64;
    let at =
        |x: i64, y: i64| height[(y.rem_euclid(n_side) * n_side + x.rem_euclid(n_side)) as usize];
    let mut rgba = Vec::with_capacity(height.len() * 4);
    for y in 0..n_side {
        for x in 0..n_side {
            let du = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dv = (at(x, y + 1) - at(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                rgba.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push((at(x, y).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    Texture2D::from_linear_rgba8(side, side, rgba).with_anisotropy(8)
}

/// Mirror-polished black obsidian gallery slabs (`4 × 4` tiles) veined with deep mineral streaks
/// and thin warm brass inlay joints: `(albedo, normal, roughness)`.
pub(super) fn obsidian_floor_maps() -> (Texture2D, Texture2D, Texture2D) {
    let tile = FLOOR_SIDE / 4;
    let count = (FLOOR_SIDE * FLOOR_SIDE) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let mut roughness = Vec::with_capacity(count * 4);
    let mut height = Vec::with_capacity(count);

    for y in 0..FLOOR_SIDE {
        for x in 0..FLOOR_SIDE {
            let (tx, ty) = ((x / tile) as i32, (y / tile) as i32);
            let (lx, ly) = ((x % tile) as f32 + 0.5, (y % tile) as f32 + 0.5);
            let to_edge = lx.min(tile as f32 - lx).min(ly.min(tile as f32 - ly));
            let tile_id = tx + ty * 4;

            let warp = fbm(x, y, FLOOR_SIDE, 4, 3, 17);
            let vein_arg = (x as f32 * 0.055 + y as f32 * 0.032 + warp * 5.2)
                .sin()
                .abs();
            let gold_vein = (1.0 - (vein_arg * 4.6).clamp(0.0, 1.0)).powi(3);
            let stone_var = 0.86 + hash(tile_id, 11) * 0.24;
            let micro = fbm(x, y, FLOOR_SIDE, 24, 2, 41);

            let is_brass_seam = to_edge < 1.35;
            let is_bevel = to_edge < 2.6;

            let h = if is_brass_seam {
                0.76
            } else if is_bevel {
                0.45 + 0.55 * ((to_edge - 1.35) / 1.25).clamp(0.0, 1.0)
            } else {
                0.96 + micro * 0.04
            };
            height.push(h);

            let rgb = if is_brass_seam {
                let b = 0.90 + micro * 0.16;
                [176.0 * b, 136.0 * b, 72.0 * b]
            } else {
                let base = [24.0, 27.0, 34.0].map(|c| c * stone_var * (0.92 + micro * 0.16));
                let vein_tint = [92.0, 76.0, 52.0];
                [
                    base[0] + vein_tint[0] * gold_vein * 0.55,
                    base[1] + vein_tint[1] * gold_vein * 0.55,
                    base[2] + vein_tint[2] * gold_vein * 0.55,
                ]
            };
            for ch in rgb {
                albedo.push(ch.clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            // Keep slab interiors close to 1.0 multiplier so material `roughness` slider drives
            // exact mirror-to-glossy roughness (`0.02..0.60`), with slightly rougher brass joints.
            let r_tex = if is_brass_seam {
                1.0
            } else {
                (0.84 + micro * 0.14 + gold_vein * 0.08).clamp(0.78, 1.0)
            };
            let r_byte = (r_tex * 255.0).round() as u8;
            roughness.extend_from_slice(&[255, r_byte, 255, 255]);
        }
    }

    (
        Texture2D::from_rgba8(FLOOR_SIDE, FLOOR_SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(FLOOR_SIDE, &height, 1.35),
        Texture2D::from_linear_rgba8(FLOOR_SIDE, FLOOR_SIDE, roughness).with_anisotropy(8),
    )
}

/// Anisotropic brushed architectural brass `(albedo, normal)` for gallery pedestals and arch ribs.
pub(super) fn brushed_brass_maps() -> (Texture2D, Texture2D) {
    let count = (MAT_SIDE * MAT_SIDE) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let mut height = Vec::with_capacity(count);

    for y in 0..MAT_SIDE {
        let streak = hash(y as i32, 73) * 0.14 + fbm(0, y, MAT_SIDE, 16, 2, 79) * 0.12;
        for x in 0..MAT_SIDE {
            let fine = fbm(x, y, MAT_SIDE, 32, 2, 83) * 0.08;
            let tone = (0.86 + streak + fine).clamp(0.72, 1.12);
            height.push((0.5 + (streak - 0.12) * 1.4 + fine).clamp(0.0, 1.0));
            for c in [218.0 * tone, 174.0 * tone, 96.0 * tone] {
                albedo.push(c.clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }

    (
        Texture2D::from_rgba8(MAT_SIDE, MAT_SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(MAT_SIDE, &height, 1.6),
    )
}

/// Vertically fluted warm travertine stone `(albedo, normal)` for sunlit colonnade pillars.
pub(super) fn fluted_travertine_maps() -> (Texture2D, Texture2D) {
    let count = (MAT_SIDE * MAT_SIDE) as usize;
    let mut albedo = Vec::with_capacity(count * 4);
    let mut height = Vec::with_capacity(count);

    for y in 0..MAT_SIDE {
        for x in 0..MAT_SIDE {
            let u = x as f32 / MAT_SIDE as f32;
            let flute = (u * std::f32::consts::TAU * 12.0).cos() * 0.5 + 0.5;
            let pores = fbm(x, y, MAT_SIDE, 16, 3, 97);
            let strata = fbm(0, y, MAT_SIDE, 8, 2, 101);
            let h = (0.35 + flute * 0.50 + pores * 0.15).clamp(0.0, 1.0);
            height.push(h);

            let shade = 0.84 + flute * 0.14 + (strata - 0.5) * 0.12 + (pores - 0.5) * 0.10;
            for c in [226.0 * shade, 210.0 * shade, 184.0 * shade] {
                albedo.push(c.clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);
        }
    }

    (
        Texture2D::from_rgba8(MAT_SIDE, MAT_SIDE, albedo).with_anisotropy(8),
        normal_map_from_height(MAT_SIDE, &height, 3.2),
    )
}
