//! Strand textures: color tint, and coverage in the alpha channel. `v` runs from root to tip.

use relic_core::math::{hash, smoothstep};
use relic_core::{Texture2D, TextureWrap};

use crate::humanoid::eyes::encode_srgb;

/// Tiles of the scalp atlas, from dense and dark for the inside to sparse for stray hairs.
pub(super) const TILES: usize = 8;
/// The first tile that is meant for the outside.
pub(super) const OUTER: usize = 3;
/// The tile of stray hairs.
pub(super) const STRAY: usize = 7;

const TILE_WIDTH: usize = 128;
const HEIGHT: usize = 512;

/// One hair of a tile, in tile units.
struct Hair {
    root: f32,
    /// Where it starts along the tile.
    start: f32,
    drift: f32,
    wave: f32,
    phase: f32,
    length: f32,
    half_width: f32,
    shade: f32,
}

impl Hair {
    /// Coverage at `(u, v)` and the shade there.
    fn cover(&self, u: f32, v: f32) -> f32 {
        if v > self.length || v < self.start {
            return 0.0;
        }
        let center =
            self.root + self.drift * v * v + self.wave * (v * 5.0 + self.phase).sin() * v.sqrt();
        let thin = smoothstep(self.length, self.length - 0.30, v);
        let half =
            self.half_width * (0.25 + 0.75 * thin) * smoothstep(self.start, self.start + 0.008, v);
        let texel = 1.0 / TILE_WIDTH as f32;
        ((half - (u - center).abs()) / texel + 0.5).clamp(0.0, 1.0)
    }
}

fn paint(tiles: usize, hairs: impl Fn(usize) -> Vec<Hair>, root: f32) -> Texture2D {
    let width = tiles * TILE_WIDTH;
    let mut rgba = vec![0; width * HEIGHT * 4];
    for tile in 0..tiles {
        let hairs = hairs(tile);
        let mean = hairs.iter().map(|h| h.shade).sum::<f32>() / hairs.len().max(1) as f32;
        for row in 0..HEIGHT {
            let v = (row as f32 + 0.5) / HEIGHT as f32;
            for col in 0..TILE_WIDTH {
                let u = (col as f32 + 0.5) / TILE_WIDTH as f32;
                let (mut alpha, mut shade) = (0.0_f32, mean);
                // Later hairs lie on top.
                for hair in &hairs {
                    let cover = hair.cover(u, v);
                    shade += (hair.shade - shade) * cover;
                    alpha += (1.0 - alpha) * cover;
                }
                let dark_root = root + (1.0 - root) * smoothstep(0.0, 0.35, v);
                let texel = encode_srgb(shade * dark_root);
                let at = (row * width + tile * TILE_WIDTH + col) * 4;
                rgba[at..at + 4].copy_from_slice(&[
                    texel,
                    texel,
                    texel,
                    (alpha * 255.0 + 0.5) as u8,
                ]);
            }
        }
    }
    Texture2D::from_rgba8(width as u32, HEIGHT as u32, rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_anisotropy(8)
}

/// Atlas of the hair on the head.
pub(super) fn strands() -> Texture2D {
    paint(
        TILES,
        |tile| {
            let (count, half_width, shade) = match tile {
                0..OUTER => (44, 0.0115, 0.42),
                STRAY => (5, 0.0065, 0.85),
                _ => (27, 0.0090, 0.78),
            };
            let tile = tile as i32;
            (0..count)
                .map(|i| {
                    let r = |k: i32| hash(tile * 97 + i, 300 + k);
                    // Fringed outline: hairs near the sides are shorter.
                    let root = 0.06 + 0.88 * (i as f32 + r(0)) / count as f32;
                    let middle = 1.0 - (2.0 * root - 1.0).abs().powi(3);
                    Hair {
                        root,
                        start: 0.010 * r(7),
                        drift: 0.16 * (r(1) - 0.5) * middle,
                        wave: 0.022 * r(2) * middle,
                        phase: 6.3 * r(3),
                        length: (0.45 + 0.55 * r(4)) * (0.72 + 0.28 * middle),
                        half_width: half_width * (0.7 + 0.6 * r(5)),
                        shade: shade * (0.35 + 1.10 * r(6)),
                    }
                })
                .collect()
        },
        0.45,
    )
}

/// Atlas of the brows (left half) and the lashes (right half).
pub(super) fn lashes() -> Texture2D {
    paint(
        2,
        |tile| {
            let (count, half_width, shade) = [(5, 0.016, 1.0), (4, 0.026, 0.12)][tile];
            let tile = tile as i32;
            (0..count)
                .map(|i| {
                    let r = |k: i32| hash(tile * 31 + i, 500 + k);
                    let at = (i as f32 + 0.25 + 0.5 * r(0)) / count as f32;
                    Hair {
                        start: 0.12 * r(7) - 0.05,
                        root: 0.18 + 0.64 * at,
                        drift: 0.26 * (at - 0.5) + 0.08 * (r(1) - 0.5),
                        wave: 0.0,
                        phase: 0.0,
                        length: 0.68 + 0.32 * r(4),
                        half_width: half_width * (0.8 + 0.4 * r(5)),
                        shade: shade * (0.7 + 0.5 * r(6)),
                    }
                })
                .collect()
        },
        1.0,
    )
}
