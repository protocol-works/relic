//! Procedural weathered travertine flagstone and dressed ashlar limestone PBR texture synthesis
//! for [`super::VirtualShadowColonnade`].

use relic_core::glam::Vec3;
use relic_core::{Texture2D, TextureFilter, TextureWrap};

/// Builds a deterministic `256 × 256` weathered travertine / ashlar limestone albedo + tangent
/// normal texture pair (`flagstone = true` for courtyard paving slabs, `false` for dressed ashlar
/// masonry blocks and fluted courses).
pub(super) fn build_masonry_textures(seed: u32, flagstone: bool) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    let hash2 = |x: i32, y: i32, s: u32| -> f32 {
        let mut h = (x.wrapping_mul(374_761_393) as u32)
            ^ (y.wrapping_mul(668_265_263) as u32)
            ^ s.wrapping_mul(2_246_822_519);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    };

    let rows = if flagstone { 6.0_f32 } else { 8.0_f32 };
    let cols = if flagstone { 6.0_f32 } else { 4.0_f32 };

    for py in 0..N {
        let v = py as f32 / N as f32;
        let row_f = v * rows;
        let row_i = row_f.floor() as i32;
        let row_local = row_f.fract();
        for px in 0..N {
            let u = px as f32 / N as f32;
            let stagger = if !flagstone && (row_i & 1) != 0 {
                0.5
            } else if flagstone && (row_i & 1) != 0 {
                0.25
            } else {
                0.0
            };
            let col_f = u * cols + stagger;
            let col_i = col_f.floor() as i32;
            let col_local = col_f.fract();

            let joint_y = (row_local.min(1.0 - row_local) * rows) < 0.055;
            let joint_x = (col_local.min(1.0 - col_local) * cols) < 0.055;
            let is_mortar = joint_x || joint_y;

            let slab_tone = hash2(col_i, row_i, seed);
            let vein = ((u * 18.84 + slab_tone * 4.0).sin() * (v * 12.56).cos()) * 0.055;
            let grain_coarse = hash2(px as i32 / 4, py as i32 / 4, seed.wrapping_add(31));
            let grain_fine = hash2(px as i32, py as i32, seed.wrapping_add(97));

            let h = if is_mortar {
                0.14 + 0.10 * grain_fine
            } else {
                (0.56 + 0.18 * slab_tone + 0.12 * grain_coarse + 0.08 * grain_fine + vein)
                    .clamp(0.0, 1.0)
            };
            height[py * N + px] = h;

            let (base_r, base_g, base_b) = if flagstone {
                (0.64_f32, 0.58_f32, 0.49_f32)
            } else {
                (0.76_f32, 0.69_f32, 0.58_f32)
            };
            let shade = if is_mortar {
                0.44 + 0.12 * grain_fine
            } else {
                0.80 + 0.22 * slab_tone + 0.10 * grain_coarse + 0.06 * grain_fine + vein
            };
            let idx = (py * N + px) * 4;
            albedo[idx] = ((base_r * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = ((base_g * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = ((base_b * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    for py in 0..N {
        let ym = (py + N - 1) % N;
        let yp = (py + 1) % N;
        for px in 0..N {
            let xm = (px + N - 1) % N;
            let xp = (px + 1) % N;
            let dx = (height[py * N + xp] - height[py * N + xm]) * 2.1;
            let dy = (height[yp * N + px] - height[ym * N + px]) * 2.1;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * N + px) * 4;
            normal[idx] = ((n.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((n.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((n.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }

    let albedo_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    let normal_tex = Texture2D::from_rgba8(N as u32, N as u32, normal)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    (albedo_tex, normal_tex)
}
