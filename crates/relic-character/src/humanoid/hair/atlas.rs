//! Strand textures: color tint, and coverage in the alpha channel. `v` runs from root to tip.

use std::hint::black_box;
use std::sync::OnceLock;

use relic_core::math::{hash, smoothstep};
use relic_core::{Texture2D, TextureWrap};

use crate::humanoid::srgb::encode_srgb;
use crate::parallel::for_each_chunk;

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

/// Where one row of a tile crosses a [`Hair`].
struct Crossing {
    center: f32,
    half: f32,
}

impl Hair {
    /// Where the row at `v` crosses this hair, if it reaches that far.
    fn crossing(&self, v: f32) -> Option<Crossing> {
        if v > self.length || v < self.start {
            return None;
        }
        let center =
            self.root + self.drift * v * v + self.wave * (v * 5.0 + self.phase).sin() * v.sqrt();
        let thin = smoothstep(self.length, self.length - 0.30, v);
        let half =
            self.half_width * (0.25 + 0.75 * thin) * smoothstep(self.start, self.start + 0.008, v);
        Some(Crossing { center, half })
    }
}

impl Crossing {
    /// Coverage at `u`.
    fn cover(&self, u: f32) -> f32 {
        let texel = 1.0 / TILE_WIDTH as f32;
        ((self.half - (u - self.center).abs()) / texel + 0.5).clamp(0.0, 1.0)
    }

    /// Texels outside of which nothing is covered.
    fn span(&self) -> std::ops::Range<usize> {
        // Half a texel of soft edge, half to the middle of a texel, and some for rounding.
        let reach = self.half + 1.5 / TILE_WIDTH as f32;
        let at = |u: f32| (u * TILE_WIDTH as f32) as usize;
        at(self.center - reach)..(at(self.center + reach) + 1).min(TILE_WIDTH)
    }
}

/// Middle of the texel in column `col` of a tile.
fn middle(col: usize) -> f32 {
    (col as f32 + 0.5) / TILE_WIDTH as f32
}

/// Brightness and coverage of the texels in the row at `v` of a tile that is `mean` bright
/// between its hairs. Work is linear in the covered texels, not in texels times hairs.
fn paint_row(hairs: &[Hair], mean: f32, v: f32) -> [(f32, f32); TILE_WIDTH] {
    let mut row = [(mean, 0.0); TILE_WIDTH];
    // Later hairs lie on top.
    for hair in hairs {
        let Some(crossing) = hair.crossing(v) else {
            continue;
        };
        for col in crossing.span() {
            let (shade, alpha) = &mut row[col];
            let cover = crossing.cover(middle(col));
            *shade += (hair.shade - *shade) * cover;
            *alpha += (1.0 - *alpha) * cover;
        }
    }
    row
}

fn paint(tiles: usize, hairs: impl Fn(usize) -> Vec<Hair>, root: f32) -> Texture2D {
    let width = tiles * TILE_WIDTH;
    let tiles: Vec<_> = (0..tiles)
        .map(|tile| {
            // Opaque to the compiler, which would otherwise work out the hashes of known tiles with
            // a sine that rounds differently from the one of the platform.
            let hairs = hairs(black_box(tile));
            let mean = hairs.iter().map(|h| h.shade).sum::<f32>() / hairs.len().max(1) as f32;
            (hairs, mean)
        })
        .collect();
    let mut rgba = vec![0; width * HEIGHT * 4];
    for_each_chunk(&mut rgba, width * 4, |row, out| {
        let v = (row as f32 + 0.5) / HEIGHT as f32;
        let dark_root = root + (1.0 - root) * smoothstep(0.0, 0.35, v);
        for (out, (hairs, mean)) in out
            .as_chunks_mut::<{ TILE_WIDTH * 4 }>()
            .0
            .iter_mut()
            .zip(&tiles)
        {
            let texels = paint_row(hairs, *mean, v);
            for (out, (shade, alpha)) in out.as_chunks_mut::<4>().0.iter_mut().zip(texels) {
                let texel = encode_srgb(shade * dark_root);
                *out = [texel, texel, texel, (alpha * 255.0 + 0.5) as u8];
            }
        }
    });
    Texture2D::from_rgba8(width as u32, HEIGHT as u32, rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_anisotropy(8)
}

/// Atlas of the hair on the head, the same for everybody.
pub(super) fn strands() -> Texture2D {
    static ATLAS: OnceLock<Texture2D> = OnceLock::new();
    ATLAS.get_or_init(paint_strands).clone()
}

fn paint_strands() -> Texture2D {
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

/// Atlas of the brows (left half) and the lashes (right half), the same for everybody.
pub(super) fn lashes() -> Texture2D {
    static ATLAS: OnceLock<Texture2D> = OnceLock::new();
    ATLAS.get_or_init(paint_lashes).clone()
}

fn paint_lashes() -> Texture2D {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_painted_hair_by_hair_equals_every_hair_at_every_texel() {
        let hairs: Vec<Hair> = (0..60)
            .map(|i| {
                let r = |k: i32| hash(i, 9000 + k);
                Hair {
                    // Some leave the tile at either side.
                    root: 1.3 * r(0) - 0.15,
                    start: 0.1 * r(1) - 0.05,
                    drift: 0.4 * (r(2) - 0.5),
                    wave: 0.05 * r(3),
                    phase: 6.3 * r(4),
                    length: 0.3 + 0.7 * r(5),
                    half_width: 0.03 * r(6),
                    shade: r(7),
                }
            })
            .collect();
        for v in (0..64).map(|row| (row as f32 + 0.5) / 64.0) {
            let row = paint_row(&hairs, 0.4, v);
            for (col, texel) in row.into_iter().enumerate() {
                let (mut shade, mut alpha) = (0.4, 0.0_f32);
                for hair in &hairs {
                    let cover = hair.crossing(v).map_or(0.0, |c| c.cover(middle(col)));
                    shade += (hair.shade - shade) * cover;
                    alpha += (1.0 - alpha) * cover;
                }
                assert_eq!(texel, (shade, alpha), "column {col} at {v}");
            }
        }
    }
}
