//! Memoized procedural textures and flipbook sprite sheets for [`super::VfxParticlesCourtyard`].

use std::f32::consts::TAU;
use std::sync::OnceLock;

use relic_core::glam::Vec3;
use relic_core::math::hash;
use relic_core::{Texture2D, TextureFilter, TextureWrap};

/// Cached procedural texture set shared across [`super::VfxParticlesCourtyard`] instances.
#[derive(Clone)]
pub(super) struct CourtyardTextures {
    pub(super) stone_albedo: Texture2D,
    pub(super) stone_normal: Texture2D,
    pub(super) cobble_albedo: Texture2D,
    pub(super) cobble_normal: Texture2D,
    pub(super) coal_albedo: Texture2D,
    pub(super) coal_emissive: Texture2D,
    pub(super) fire_atlas: Texture2D,
    pub(super) smoke_atlas: Texture2D,
}

pub(super) fn shared_courtyard_textures() -> &'static CourtyardTextures {
    static TEXTURES: OnceLock<CourtyardTextures> = OnceLock::new();
    TEXTURES.get_or_init(|| {
        let (stone_albedo, stone_normal) = build_courtyard_stone_textures(0x2741, false);
        let (cobble_albedo, cobble_normal) = build_courtyard_stone_textures(0x5913, true);
        let (coal_albedo, coal_emissive) = build_coal_bed_textures();
        let fire_atlas = build_fire_flipbook_atlas();
        let smoke_atlas = build_smoke_flipbook_atlas();
        CourtyardTextures {
            stone_albedo,
            stone_normal,
            cobble_albedo,
            cobble_normal,
            coal_albedo,
            coal_emissive,
            fire_atlas,
            smoke_atlas,
        }
    })
}

/// Smooth 2D value noise in `0.0..=1.0` evaluated from deterministic integer lattice hashes.
fn value_noise_2d(x: f32, y: f32, seed: i32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);

    let sample =
        |ix: i32, iy: i32| -> f32 { hash(ix.wrapping_mul(193) ^ iy.wrapping_mul(977), seed) };
    let n00 = sample(xi, yi);
    let n10 = sample(xi + 1, yi);
    let n01 = sample(xi, yi + 1);
    let n11 = sample(xi + 1, yi + 1);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    nx0 + (nx1 - nx0) * uy
}

/// Three-octave fractional Brownian motion in `0.0..=1.0`.
fn fbm_2d(x: f32, y: f32, seed: i32) -> f32 {
    let a = value_noise_2d(x, y, seed);
    let b = value_noise_2d(x * 2.07 + 5.3, y * 2.07 - 3.1, seed.wrapping_add(37));
    let c = value_noise_2d(x * 4.19 - 2.7, y * 4.19 + 7.9, seed.wrapping_add(109));
    (a * 0.54 + b * 0.31 + c * 0.15).clamp(0.0, 1.0)
}

/// Builds a deterministic `256 × 256` weathered ashlar stone or dark courtyard cobblestone
/// `(albedo, tangent_normal)` texture pair.
fn build_courtyard_stone_textures(seed: i32, cobblestone: bool) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut normal = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    let rows = if cobblestone { 10.0_f32 } else { 7.0_f32 };
    let cols = if cobblestone { 8.0_f32 } else { 4.0_f32 };

    for py in 0..N {
        let v = py as f32 / N as f32;
        let row_f = v * rows;
        let row_i = row_f.floor() as i32;
        let row_local = row_f.fract();

        for px in 0..N {
            let u = px as f32 / N as f32;
            let stagger = if (row_i & 1) != 0 { 0.5 } else { 0.0 };
            let col_f = u * cols + stagger;
            let col_i = col_f.floor() as i32;
            let col_local = col_f.fract();

            let edge_y = row_local.min(1.0 - row_local) * rows;
            let edge_x = col_local.min(1.0 - col_local) * cols;
            let joint = if cobblestone {
                let dx = (col_local - 0.5) * 2.0;
                let dy = (row_local - 0.5) * 2.0;
                (dx * dx + dy * dy) > 0.78
            } else {
                edge_y < 0.06 || edge_x < 0.055
            };

            let block_tone = hash(col_i.wrapping_mul(311) ^ row_i.wrapping_mul(733), seed);
            let grain = fbm_2d(u * 18.0, v * 18.0, seed.wrapping_add(19));
            let micro = hash(
                (px as i32).wrapping_mul(73) ^ (py as i32).wrapping_mul(179),
                seed.wrapping_add(53),
            );

            let h = if joint {
                0.14 + 0.10 * micro
            } else {
                (0.52 + 0.22 * block_tone + 0.18 * grain + 0.06 * micro).clamp(0.0, 1.0)
            };
            height[py * N + px] = h;

            let (br, bg, bb) = if cobblestone {
                (0.27, 0.26, 0.25)
            } else {
                (0.39, 0.35, 0.31)
            };
            let shade = if joint {
                0.38 + 0.12 * micro
            } else {
                0.76 + 0.26 * block_tone + 0.14 * grain
            };
            let idx = (py * N + px) * 4;
            albedo[idx] = ((br * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = ((bg * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = ((bb * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    for py in 0..N {
        let ym = (py + N - 1) % N;
        let yp = (py + 1) % N;
        for px in 0..N {
            let xm = (px + N - 1) % N;
            let xp = (px + 1) % N;
            let dx = (height[py * N + xp] - height[py * N + xm]) * 2.4;
            let dy = (height[yp * N + px] - height[ym * N + px]) * 2.4;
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

/// Builds a `128 × 128` charred coal bed `(albedo, emissive)` texture pair with glowing ember
/// fissures between dark charcoal chunks.
fn build_coal_bed_textures() -> (Texture2D, Texture2D) {
    const N: usize = 128;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut emissive = vec![0_u8; N * N * 4];

    for py in 0..N {
        let v = py as f32 / N as f32;
        for px in 0..N {
            let u = px as f32 / N as f32;
            let n1 = fbm_2d(u * 9.5, v * 9.5, 401);
            let n2 = fbm_2d(u * 19.0 + 3.7, v * 19.0 - 2.1, 887);
            let ridge = (1.0 - (n1 - 0.50).abs() * 5.2).clamp(0.0, 1.0);
            let hot = (ridge * (0.55 + 0.65 * n2)).powf(1.5).clamp(0.0, 1.0);

            let idx = (py * N + px) * 4;
            let ash = (0.06 + 0.08 * n2) * (1.0 - hot * 0.5);
            albedo[idx] = ((ash + hot * 0.35).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = ((ash * 0.92 + hot * 0.14).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = ((ash * 0.88 + hot * 0.04).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;

            let er = (hot * 1.15).clamp(0.0, 1.0);
            let eg = (hot * hot * 0.72).clamp(0.0, 1.0);
            let eb = (hot * hot * hot * 0.22).clamp(0.0, 1.0);
            emissive[idx] = (er * 255.0) as u8;
            emissive[idx + 1] = (eg * 255.0) as u8;
            emissive[idx + 2] = (eb * 255.0) as u8;
            emissive[idx + 3] = 255;
        }
    }

    let a_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    let e_tex = Texture2D::from_rgba8(N as u32, N as u32, emissive)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    (a_tex, e_tex)
}

/// Builds a `256 × 256` `4 × 4` (16-frame) cyclic animated fire-flame flipbook sprite sheet.
///
/// Tile UV `v = 0` corresponds to the top of the billboard (`+Y`) and `v = 1` to the base (`-Y`),
/// with turbulent upward-advected flame tongues cycling seamlessly across the 16 frames.
fn build_fire_flipbook_atlas() -> Texture2D {
    const ATLAS: usize = 256;
    const GRID: usize = 4;
    const TILE: usize = ATLAS / GRID;
    let mut pixels = vec![0_u8; ATLAS * ATLAS * 4];

    for frame in 0..(GRID * GRID) {
        let col = frame % GRID;
        let row = frame / GRID;
        let phase = frame as f32 / (GRID * GRID) as f32;
        let angle = phase * TAU;
        let cx_off = angle.cos() * 1.15;
        let cy_off = angle.sin() * 1.15;

        for ty in 0..TILE {
            let v = (ty as f32 + 0.5) / TILE as f32;
            let up = 1.0 - v;
            for tx in 0..TILE {
                let u = (tx as f32 + 0.5) / TILE as f32;
                let x = (u - 0.5) * 2.0;

                let half_width = (0.76 * (1.0 - up).powf(0.58) + 0.10 * (1.0 - up * up)).max(0.04);
                let sway = (up * 5.2 - angle).sin() * (0.14 * up * up)
                    + (up * 9.4 - angle * 2.0).cos() * (0.06 * up);
                let dx = (x - sway) / half_width;

                let turb = fbm_2d(
                    u * 5.4 + cx_off,
                    up * 6.2 - phase * 2.0 + cy_off * 0.35,
                    1_337,
                );
                let detail = fbm_2d(u * 11.0 - cy_off, up * 12.5 + cx_off, 2_903);

                let radial = (1.0 - dx * dx).max(0.0);
                let vertical = (up * 5.5).clamp(0.0, 1.0) * ((1.0 - up) * 1.45).clamp(0.0, 1.0);
                let border_guard = ((u.min(1.0 - u).min(v.min(1.0 - v))) * 9.0).clamp(0.0, 1.0);

                let raw_heat = radial * vertical * (0.58 + 0.62 * turb + 0.24 * detail);
                let heat = (raw_heat * border_guard).clamp(0.0, 1.0);
                if heat <= 0.015 {
                    continue;
                }

                let core = heat.powf(1.8);
                let r = (heat * 2.3).clamp(0.0, 1.0);
                let g = (heat.powf(1.35) * 1.45).clamp(0.0, 1.0);
                let b = (core * core * 1.15).clamp(0.0, 1.0);
                let alpha = ((heat - 0.015) * 1.32).clamp(0.0, 1.0).powf(0.85);

                let ax = col * TILE + tx;
                let ay = row * TILE + ty;
                let idx = (ay * ATLAS + ax) * 4;
                pixels[idx] = (r * 255.0) as u8;
                pixels[idx + 1] = (g * 255.0) as u8;
                pixels[idx + 2] = (b * 255.0) as u8;
                pixels[idx + 3] = (alpha * 255.0) as u8;
            }
        }
    }

    Texture2D::from_rgba8(ATLAS as u32, ATLAS as u32, pixels)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
}

/// Builds a `256 × 256` `2 × 2` (4-frame) billowing volumetric cloud/smoke flipbook texture with
/// neutral albedo so directional + hemisphere wrap lighting and Beer-Lambert silver-lining rim
/// transmittance sculpt the smoke puffs cleanly.
fn build_smoke_flipbook_atlas() -> Texture2D {
    const ATLAS: usize = 256;
    const GRID: usize = 2;
    const TILE: usize = ATLAS / GRID;
    let mut pixels = vec![0_u8; ATLAS * ATLAS * 4];

    for frame in 0..(GRID * GRID) {
        let col = frame % GRID;
        let row = frame / GRID;
        let seed = 7_100 + (frame as i32) * 131;
        let spread = 0.72 + frame as f32 * 0.06;

        for ty in 0..TILE {
            let v = (ty as f32 + 0.5) / TILE as f32;
            let py = (v - 0.5) * 2.0;
            for tx in 0..TILE {
                let u = (tx as f32 + 0.5) / TILE as f32;
                let px = (u - 0.5) * 2.0;
                let r = (px * px + py * py).sqrt();
                if r >= 0.96 {
                    continue;
                }

                let lobes = fbm_2d(u * 4.6 + 1.3, v * 4.6 + 2.1, seed);
                let wisps = fbm_2d(u * 9.8 - 0.7, v * 9.8 + 4.4, seed + 53);
                let falloff = (1.0 - (r / spread).clamp(0.0, 1.0).powf(1.65)).max(0.0);
                let border = (1.0 - (r / 0.96).powf(4.0)).clamp(0.0, 1.0);
                let density =
                    (falloff * border * (0.48 + 0.58 * lobes + 0.24 * wisps)).clamp(0.0, 1.0);
                if density <= 0.01 {
                    continue;
                }

                let self_shade = (0.84 + 0.16 * lobes - 0.06 * py).clamp(0.68, 1.0);
                let tone = (self_shade * 242.0) as u8;
                let ax = col * TILE + tx;
                let ay = row * TILE + ty;
                let idx = (ay * ATLAS + ax) * 4;
                pixels[idx] = tone;
                pixels[idx + 1] = tone;
                pixels[idx + 2] = (self_shade * 248.0).min(255.0) as u8;
                pixels[idx + 3] = (density.powf(0.92) * 235.0) as u8;
            }
        }
    }

    Texture2D::from_rgba8(ATLAS as u32, ATLAS as u32, pixels)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
}
