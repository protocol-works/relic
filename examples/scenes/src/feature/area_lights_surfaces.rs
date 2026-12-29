//! Procedural veined Nero Marquina dark marble and pitted architectural concrete textures and
//! materials for the `area-lights` showcase scene.

use std::f32::consts::TAU;

use relic_core::math::hash;
use relic_core::{StandardMaterial, Texture2D, TextureId};

/// Deterministic tileable `size × size` Nero Marquina veined dark marble albedo texture.
pub(super) fn dark_marble_texture(size: u32) -> Texture2D {
    let inv = 1.0 / size as f32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        let v = (y as f32 + 0.5) * inv;
        for x in 0..size {
            let u = (x as f32 + 0.5) * inv;
            let warp = 0.28 * (TAU * (u * 2.0 + v)).sin()
                + 0.16 * (TAU * (u * 3.0 - v * 2.0)).cos()
                + 0.08 * (TAU * (u * 5.0 + v * 4.0)).sin();
            let primary = ((TAU * (u + v * 2.0) + warp * 2.6).sin()).abs();
            let secondary = ((TAU * (u * 2.0 - v * 3.0) - warp * 3.2).cos()).abs();
            let vein_a = (1.0 - primary).clamp(0.0, 1.0).powi(14);
            let vein_b = (1.0 - secondary).clamp(0.0, 1.0).powi(20) * 0.65;
            let cloud = 0.5 + 0.5 * (TAU * (u - v) + warp).cos();
            let vein = (vein_a + vein_b).clamp(0.0, 1.0);
            let r = (13.0 + 9.0 * cloud + 158.0 * vein).clamp(0.0, 255.0) as u8;
            let g = (15.0 + 11.0 * cloud + 154.0 * vein).clamp(0.0, 255.0) as u8;
            let b = (21.0 + 14.0 * cloud + 146.0 * vein).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

/// Deterministic tileable `size × size` pitted architectural concrete albedo & normal pair.
pub(super) fn rough_concrete_textures(size: u32) -> (Texture2D, Texture2D) {
    let n = size as i32;
    let mut height = vec![0.0_f32; (size * size) as usize];
    for y in 0..n {
        for x in 0..n {
            let fine = hash(y * 197 + x, 3);
            let gx = (x / 2) % (n / 2).max(1);
            let gy = (y / 2) % (n / 2).max(1);
            let med = hash(gy * 131 + gx, 11);
            let cx = (x / 4) % (n / 4).max(1);
            let cy = (y / 4) % (n / 4).max(1);
            let coarse = hash(cy * 73 + cx, 29);
            let pit = if fine < 0.045 { -0.38 } else { 0.0 };
            let seam = if y % (n / 2).max(1) == 0 || x % (n / 2).max(1) == 0 {
                -0.22
            } else {
                0.0
            };
            height[(y * n + x) as usize] = 0.45 * coarse + 0.35 * med + 0.20 * fine + pit + seam;
        }
    }

    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut normal = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let h = height[(y * n + x) as usize];
            let base = (96.0 + 48.0 * h).clamp(48.0, 168.0);
            albedo.extend_from_slice(&[
                (base * 0.99) as u8,
                (base * 1.00) as u8,
                (base * 1.04).min(255.0) as u8,
                255,
            ]);

            let hx0 = height[(y * n + (x - 1).rem_euclid(n)) as usize];
            let hx1 = height[(y * n + (x + 1).rem_euclid(n)) as usize];
            let hy0 = height[((y - 1).rem_euclid(n) * n + x) as usize];
            let hy1 = height[((y + 1).rem_euclid(n) * n + x) as usize];
            let dx = (hx0 - hx1) * 1.35;
            let dy = (hy0 - hy1) * 1.35;
            let len = (dx * dx + dy * dy + 1.0).sqrt();
            let encode = |c: f32| ((c / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            normal.extend_from_slice(&[encode(dx), encode(dy), encode(1.0), 255]);
        }
    }
    (
        Texture2D::from_rgba8(size, size, albedo),
        Texture2D::from_linear_rgba8(size, size, normal),
    )
}

pub(super) fn dark_marble_material(albedo: TextureId, roughness: f32) -> StandardMaterial {
    StandardMaterial::dielectric_hex(0xd8dde8, roughness)
        .with_albedo_map(albedo)
        .with_clearcoat(0.55, (roughness * 0.7).clamp(0.04, 0.5))
}

pub(super) fn rough_concrete_material(albedo: TextureId, normal: TextureId) -> StandardMaterial {
    StandardMaterial::dielectric_hex(0xc8ccd4, 0.88)
        .with_albedo_map(albedo)
        .with_normal_map(normal)
        .with_normal_scale(0.85)
        .with_rim(0.0)
}
