//! Memoized procedural architectural mosaic, veined stone, ceramic glaze, and damascened metal
//! textures (`72` distinct `Texture2D` assets) for [`super::BindlessMdiGallery`].

use std::f32::consts::TAU;
use std::sync::OnceLock;

use relic_core::Texture2D;
use relic_core::math::hash;

/// Total distinct procedural `albedo_map` textures authored for the gallery (`64` exhibit
/// pedestals/artifacts + `8` architectural parterre & frieze medallions).
pub(super) const GALLERY_TEXTURE_COUNT: usize = 72;

const EXHIBIT_PALETTES: [(u32, u32, u32); 16] = [
    (0xd96b43, 0x1e3a5f, 0xf2d184), // Terracotta, Lapis & Gold Leaf
    (0x1b6b52, 0xd4a853, 0xf5efe6), // Verde Antico, Brass & Ivory
    (0x8c2d38, 0xe8c39e, 0x2a1f24), // Porphyry Crimson & Travertine
    (0x234e8c, 0xf4f1ea, 0xc89b3c), // Cobalt Delft, Porcelain & Gilt
    (0xc98a3a, 0x2c363f, 0xf7e7ce), // Siena Ochre, Basalt & Cream
    (0x2f7f7a, 0xe07a5f, 0xf2cc8f), // Turquoise Cloisonné & Coral
    (0x5b3e7a, 0xe6be68, 0xede6f2), // Amethyst Inlay & Electrum
    (0x9e472a, 0x456b56, 0xead7b7), // Etruscan Rust & Sage Patina
    (0x1f4068, 0x5bc0be, 0xf6f4d2), // Aegean Indigo & Seafoam Glaze
    (0x7a5c3c, 0xd9b36c, 0x231f20), // Smoked Bronze, Amber & Obsidian
    (0xb84a39, 0x3b6e8c, 0xf3e5ab), // Cinnabar, Cerulean & Parchment
    (0x3a6351, 0xe48257, 0xf2edd7), // Celadon Jade & Persimmon
    (0x6d3b47, 0xd4a373, 0xfaedcd), // Rosso Levanto & Sandstone
    (0x28527a, 0xf4d160, 0x8ac4d0), // Byzantine Azure & Sunburst Gold
    (0x8f5d38, 0xc4d6b0, 0x2b2d2f), // Copper Verdigris & Charcoal
    (0xa23e48, 0xffcb69, 0x264653), // Venetian Ruby, Saffron & Slate
];

#[inline]
const fn unpack_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
    ]
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

#[inline]
fn pack_rgba8(rgb: [f32; 3]) -> [u8; 4] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        255,
    ]
}

fn value_noise(x: f32, y: f32, seed: i32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let xf = x - x.floor();
    let yf = y - y.floor();
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let h = |dx: i32, dy: i32| hash((xi + dx).wrapping_mul(73856093) ^ (yi + dy), seed);
    let n00 = h(0, 0);
    let n10 = h(1, 0);
    let n01 = h(0, 1);
    let n11 = h(1, 1);
    let nx0 = n00 + (n10 - n00) * u;
    let nx1 = n01 + (n11 - n01) * u;
    nx0 + (nx1 - nx0) * v
}

fn generate_architectural_texture(slot: usize) -> Texture2D {
    const DIM: u32 = 64;
    let (c0_hex, c1_hex, c2_hex) = EXHIBIT_PALETTES[slot % EXHIBIT_PALETTES.len()];
    let c0 = unpack_rgb(c0_hex);
    let c1 = unpack_rgb(c1_hex);
    let c2 = unpack_rgb(c2_hex);
    let motif = slot / EXHIBIT_PALETTES.len(); // 0..=4 distinct procedural families
    let freq = 2.0 + (slot % 5) as f32;
    let phase = (slot as f32) * 0.618_034;
    let seed = (slot as i32 + 1) * 197;

    let mut rgba = Vec::with_capacity((DIM * DIM * 4) as usize);
    for py in 0..DIM {
        let v = (py as f32 + 0.5) / (DIM as f32);
        for px in 0..DIM {
            let u = (px as f32 + 0.5) / (DIM as f32);
            let grain = (value_noise(u * 18.0, v * 18.0, seed) - 0.5) * 0.10;
            let rgb = match motif {
                // Family 0: Coffered Byzantine mosaic diamond & star inlay with mortar joints.
                0 => {
                    let gu = (u * freq).fract() - 0.5;
                    let gv = (v * freq).fract() - 0.5;
                    let diamond = gu.abs() + gv.abs();
                    let ring = (gu * gu + gv * gv).sqrt();
                    let grout = gu.abs().max(gv.abs()) > 0.45;
                    if grout {
                        lerp_rgb(c1, [0.14, 0.13, 0.12], 0.65)
                    } else if diamond < 0.24 {
                        lerp_rgb(c2, c0, (diamond / 0.24) * 0.45)
                    } else if ring < 0.40 {
                        c0
                    } else {
                        c1
                    }
                }
                // Family 1: Veined architectural marble & travertine strata.
                1 => {
                    let n1 = value_noise(u * 5.0 + phase, v * 5.0, seed);
                    let n2 = value_noise(u * 11.0, v * 11.0 + phase, seed + 31);
                    let vein_arg = (u * freq * 0.7 + v * 1.4 + n1 * 1.6 + n2 * 0.65) * TAU;
                    let vein = (1.0 - vein_arg.sin().abs()).powi(4);
                    let base = lerp_rgb(c0, c2, n1 * 0.65 + 0.18);
                    lerp_rgb(base, c1, vein * 0.85)
                }
                // Family 2: Concentric rosette & fluted sun-medallion relief tile.
                2 => {
                    let cu = u - 0.5;
                    let cv = v - 0.5;
                    let r = (cu * cu + cv * cv).sqrt() * 2.0;
                    let theta = cv.atan2(cu);
                    let petals = 6.0 + ((slot % 4) * 2) as f32;
                    let wave = 0.5 + 0.5 * (theta * petals + r * 5.0 + phase).cos();
                    let band = ((r * freq).fract() - 0.5).abs() * 2.0;
                    let inner = lerp_rgb(c1, c0, wave * 0.8);
                    lerp_rgb(inner, c2, (1.0 - band).powi(3) * 0.75)
                }
                // Family 3: Herringbone & ashlar geometric coursework with gilded border bands.
                3 => {
                    let su = u * (freq + 1.0);
                    let sv = v * (freq + 1.0);
                    let row = sv.floor() as i32;
                    let shifted_u = su + if row & 1 == 1 { 0.5 } else { 0.0 };
                    let cell_id = (shifted_u.floor() as i32).wrapping_mul(17) ^ row;
                    let bu = shifted_u.fract();
                    let bv = sv.fract();
                    let mortar = !(0.07..=0.93).contains(&bu) || !(0.09..=0.91).contains(&bv);
                    if mortar {
                        lerp_rgb(c2, [0.16, 0.15, 0.14], 0.55)
                    } else {
                        let tint = hash(cell_id, seed);
                        let brick = lerp_rgb(c0, c1, tint * 0.75);
                        lerp_rgb(brick, c2, ((bv - 0.5).abs() * 0.35).clamp(0.0, 1.0))
                    }
                }
                // Family 4+: Damascened chevron & cloisonné enamel wave pattern.
                _ => {
                    let chevron = ((u * freq * 1.5).fract() - 0.5).abs() * 2.0;
                    let wave = ((v * freq + chevron * 0.65 + phase).fract() - 0.5).abs() * 2.0;
                    let wire = (wave - 0.48).abs() < 0.07;
                    if wire {
                        c2
                    } else if wave < 0.48 {
                        c0
                    } else {
                        c1
                    }
                }
            };
            rgba.extend_from_slice(&pack_rgba8([
                rgb[0] + grain,
                rgb[1] + grain,
                rgb[2] + grain,
            ]));
        }
    }

    Texture2D::from_rgba8(DIM, DIM, rgba)
}

/// Returns the process-memoized array of [`GALLERY_TEXTURE_COUNT`] (`72`) distinct procedural
/// architectural `Texture2D`s so repeated `FeatureDeck::new()` instantiations in tests perform
/// zero redundant texel synthesis.
pub(super) fn gallery_textures() -> &'static [Texture2D; GALLERY_TEXTURE_COUNT] {
    static CACHE: OnceLock<[Texture2D; GALLERY_TEXTURE_COUNT]> = OnceLock::new();
    CACHE.get_or_init(|| std::array::from_fn(generate_architectural_texture))
}
