//! Memoized procedural PBR textures for [`super::SnowTrailsCourtyard`].

use std::sync::OnceLock;

use relic_core::glam::Vec3;
use relic_core::math::hash;
use relic_core::{Texture2D, TextureFilter, TextureWrap};

/// Cached procedural texture set shared across [`super::SnowTrailsCourtyard`] instances.
#[derive(Clone)]
pub(super) struct AlpineTextures {
    pub(super) granite_albedo: Texture2D,
    pub(super) granite_normal: Texture2D,
    pub(super) bronze_albedo: Texture2D,
    pub(super) bronze_normal: Texture2D,
    pub(super) timber_albedo: Texture2D,
    pub(super) timber_normal: Texture2D,
    pub(super) snowflake_sprite: Texture2D,
}

pub(super) fn shared_alpine_textures() -> &'static AlpineTextures {
    static TEXTURES: OnceLock<AlpineTextures> = OnceLock::new();
    TEXTURES.get_or_init(|| {
        let (granite_albedo, granite_normal) = build_granite_ashlar_textures(0x41a7);
        let (bronze_albedo, bronze_normal) = build_engraved_bronze_textures(0x7c39);
        let (timber_albedo, timber_normal) = build_larch_timber_textures(0x29e1);
        let snowflake_sprite = build_snowflake_sprite();
        AlpineTextures {
            granite_albedo,
            granite_normal,
            bronze_albedo,
            bronze_normal,
            timber_albedo,
            timber_normal,
            snowflake_sprite,
        }
    })
}

fn value_noise_2d(x: f32, y: f32, seed: i32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);

    let sample =
        |ix: i32, iy: i32| -> f32 { hash(ix.wrapping_mul(197) ^ iy.wrapping_mul(983), seed) };
    let n00 = sample(xi, yi);
    let n10 = sample(xi + 1, yi);
    let n01 = sample(xi, yi + 1);
    let n11 = sample(xi + 1, yi + 1);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    nx0 + (nx1 - nx0) * uy
}

fn fbm_2d(x: f32, y: f32, seed: i32) -> f32 {
    let a = value_noise_2d(x, y, seed);
    let b = value_noise_2d(x * 2.09 + 4.1, y * 2.09 - 2.7, seed.wrapping_add(41));
    let c = value_noise_2d(x * 4.23 - 1.9, y * 4.23 + 6.3, seed.wrapping_add(113));
    (a * 0.54 + b * 0.31 + c * 0.15).clamp(0.0, 1.0)
}

fn height_to_normal_tex(height: &[f32], n: usize, strength: f32) -> Texture2D {
    let mut normal = vec![0_u8; n * n * 4];
    for py in 0..n {
        let ym = (py + n - 1) % n;
        let yp = (py + 1) % n;
        for px in 0..n {
            let xm = (px + n - 1) % n;
            let xp = (px + 1) % n;
            let dx = (height[py * n + xp] - height[py * n + xm]) * strength;
            let dy = (height[yp * n + px] - height[ym * n + px]) * strength;
            let nv = Vec3::new(-dx, -dy, 1.0).normalize();
            let idx = (py * n + px) * 4;
            normal[idx] = ((nv.x * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 1] = ((nv.y * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 2] = ((nv.z * 0.5 + 0.5) * 255.0) as u8;
            normal[idx + 3] = 255;
        }
    }
    Texture2D::from_linear_rgba8(n as u32, n as u32, normal)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear)
}

/// Builds a `256 × 256` alpine cut-granite ashlar `(albedo, normal)` texture pair with frost
/// accumulation in mortar seams.
fn build_granite_ashlar_textures(seed: i32) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];
    let rows = 6.0_f32;
    let cols = 3.0_f32;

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
            let joint = edge_y < 0.055 || edge_x < 0.05;

            let block_var = hash(col_i.wrapping_mul(313) ^ row_i.wrapping_mul(739), seed);
            let grain = fbm_2d(u * 16.0, v * 16.0, seed.wrapping_add(23));
            let speckle = fbm_2d(u * 42.0, v * 42.0, seed.wrapping_add(71));

            let h = if joint {
                0.16 + 0.08 * speckle
            } else {
                (0.54 + 0.20 * block_var + 0.18 * grain + 0.08 * speckle).clamp(0.0, 1.0)
            };
            height[py * N + px] = h;

            // Cool alpine blue-grey granite with subtle rime frost catching upper mortar crevices.
            let frost = if joint && row_local < 0.12 { 0.28 } else { 0.0 };
            let shade = if joint {
                0.42 + 0.12 * speckle
            } else {
                0.74 + 0.24 * block_var + 0.16 * grain + 0.08 * (speckle - 0.5)
            };
            let r = (0.44 * shade + frost).clamp(0.0, 1.0);
            let g = (0.46 * shade + frost * 1.04).clamp(0.0, 1.0);
            let b = (0.50 * shade + frost * 1.10).clamp(0.0, 1.0);
            let idx = (py * N + px) * 4;
            albedo[idx] = (r * 255.0) as u8;
            albedo[idx + 1] = (g * 255.0) as u8;
            albedo[idx + 2] = (b * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    let albedo_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    let normal_tex = height_to_normal_tex(&height, N, 2.6);
    (albedo_tex, normal_tex)
}

/// Builds a `256 × 256` brushed patinated observatory bronze `(albedo, normal)` pair with
/// engraved meridian rings so sphere rolling motion reads crisply.
fn build_engraved_bronze_textures(seed: i32) -> (Texture2D, Texture2D) {
    const N: usize = 256;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    for py in 0..N {
        let v = py as f32 / N as f32;
        let eq_band =
            (v - 0.5).abs() < 0.045 || (v - 0.28).abs() < 0.018 || (v - 0.72).abs() < 0.018;
        for px in 0..N {
            let u = px as f32 / N as f32;
            let meridian_tick = ((u * 12.0).fract() - 0.5).abs() < 0.05 && (v - 0.5).abs() < 0.09;
            let brushed = fbm_2d(u * 28.0, v * 6.0, seed);
            let patina = fbm_2d(u * 9.0 + 2.1, v * 9.0 - 1.4, seed.wrapping_add(67));
            let groove = eq_band || meridian_tick;

            height[py * N + px] = if groove {
                0.24 + 0.08 * brushed
            } else {
                0.62 + 0.18 * brushed + 0.08 * patina
            };

            let (r, g, b) = if groove {
                // Warm bright inlaid brass meridian bands contrasting dark patinated bronze.
                (0.86, 0.68, 0.36)
            } else {
                let tone = 0.78 + 0.26 * brushed;
                let verdigris = (patina - 0.62).max(0.0) * 0.55;
                (
                    (0.68 * tone - verdigris * 0.22).clamp(0.0, 1.0),
                    (0.47 * tone + verdigris * 0.16).clamp(0.0, 1.0),
                    (0.26 * tone + verdigris * 0.18).clamp(0.0, 1.0),
                )
            };
            let idx = (py * N + px) * 4;
            albedo[idx] = (r * 255.0) as u8;
            albedo[idx + 1] = (g * 255.0) as u8;
            albedo[idx + 2] = (b * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    let albedo_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    let normal_tex = height_to_normal_tex(&height, N, 2.2);
    (albedo_tex, normal_tex)
}

/// Builds a `128 × 128` weathered alpine larch timber `(albedo, normal)` texture pair for the
/// expedition sled deck and pine trunks.
fn build_larch_timber_textures(seed: i32) -> (Texture2D, Texture2D) {
    const N: usize = 128;
    let mut albedo = vec![0_u8; N * N * 4];
    let mut height = vec![0.5_f32; N * N];

    for py in 0..N {
        let v = py as f32 / N as f32;
        let plank_joint = ((v * 4.0).fract() - 0.5).abs() > 0.46;
        for px in 0..N {
            let u = px as f32 / N as f32;
            let fiber = fbm_2d(u * 6.0, v * 32.0, seed);
            let ring = (v * 26.0 + fiber * 3.2).sin() * 0.5 + 0.5;
            height[py * N + px] = if plank_joint {
                0.15
            } else {
                0.52 + 0.24 * fiber + 0.14 * ring
            };
            let shade = if plank_joint {
                0.36
            } else {
                0.72 + 0.28 * fiber + 0.14 * ring
            };
            let idx = (py * N + px) * 4;
            albedo[idx] = ((0.44 * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = ((0.30 * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = ((0.19 * shade).clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
        }
    }

    let albedo_tex = Texture2D::from_rgba8(N as u32, N as u32, albedo)
        .with_wrap(TextureWrap::Repeat)
        .with_filter(TextureFilter::Linear);
    let normal_tex = height_to_normal_tex(&height, N, 2.0);
    (albedo_tex, normal_tex)
}

/// Builds a `64 × 64` soft 6-ray crystalline snowflake billboard texture.
fn build_snowflake_sprite() -> Texture2D {
    const N: usize = 64;
    let mut rgba = vec![0_u8; N * N * 4];
    let center = (N as f32 - 1.0) * 0.5;
    for py in 0..N {
        let dy = (py as f32 - center) / center;
        for px in 0..N {
            let dx = (px as f32 - center) / center;
            let r = (dx * dx + dy * dy).sqrt();
            if r >= 1.0 {
                continue;
            }
            let angle = dy.atan2(dx);
            let spoke = (angle * 6.0).cos().max(0.0).powf(4.0);
            let core = (1.0 - r).powf(2.2);
            let alpha = ((core * 0.82 + spoke * (1.0 - r).powf(1.4) * 0.45) * (1.0 - r * r))
                .clamp(0.0, 1.0);
            let idx = (py * N + px) * 4;
            rgba[idx] = 246;
            rgba[idx + 1] = 250;
            rgba[idx + 2] = 255;
            rgba[idx + 3] = (alpha * 255.0).round() as u8;
        }
    }
    Texture2D::from_rgba8(N as u32, N as u32, rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
}
