//! Woven and knitted cloth: tiling maps for the panels of a garment and for its edges.

use std::f32::consts::TAU;
use std::sync::OnceLock;

use glam::Vec3;
use relic_core::math::{hash, smoothstep};
use relic_core::{Texture2D, TextureWrap};

use super::eyes::encode_srgb;
use crate::character::SurfaceMaps;
use crate::parallel::for_each_chunk;

/// Meters covered by one tile.
pub(super) const TILE: f32 = 0.08;
/// Width in meters of the hems and the collar.
pub(super) const TRIM: f32 = 0.016;
const SIZE: usize = 512;
const TRIM_ROWS: usize = 256;

/// What a garment is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fabric {
    /// Knitted cotton of a shirt.
    Jersey,
    /// Twill with a pale weft.
    Denim,
}

/// Height in meters and brightness of the cloth at a point of the tile.
type Texel = (f32, f32);

impl Fabric {
    /// Maps of the panels, tiling every [`TILE`] meters.
    pub(super) fn panel(self) -> SurfaceMaps {
        static MAPS: [OnceLock<SurfaceMaps>; 2] = [OnceLock::new(), OnceLock::new()];
        MAPS[self as usize]
            .get_or_init(|| {
                let texel = TILE / SIZE as f32;
                bake(SIZE, [texel; 2], |u, v| self.weave(u, v))
            })
            .clone()
    }

    /// Maps of the edges. `u` runs along the edge as in [`Self::panel`]; the upper half of `v` is
    /// a ribbed collar and the lower half a stitched hem, each from the edge inwards.
    pub(super) fn trim(self) -> SurfaceMaps {
        static MAPS: [OnceLock<SurfaceMaps>; 2] = [OnceLock::new(), OnceLock::new()];
        MAPS[self as usize]
            .get_or_init(|| {
                let texel = [TILE / SIZE as f32, 2.0 * TRIM / TRIM_ROWS as f32];
                bake(TRIM_ROWS, texel, |u, v| {
                    if v < 0.5 {
                        rib(u, 2.0 * v)
                    } else {
                        self.hem(u, 2.0 * v - 1.0)
                    }
                })
            })
            .clone()
    }

    fn weave(self, u: f32, v: f32) -> Texel {
        match self {
            Self::Jersey => {
                // Columns of interlocking loops, each a slanted pair of yarns.
                let (cols, rows) = (84.0, 104.0);
                let across = (u * cols).fract() - 0.5;
                let slant = (v * rows + 1.2 * across.abs()).fract() - 0.5;
                let yarn = (1.0 - (2.0 * across.abs() - 0.5).abs() * 1.6).max(0.0)
                    * (1.0 - 1.5 * slant.abs()).max(0.0);
                let uneven = tiled_noise(u, v, 24, 7) - 0.5;
                (
                    110e-6 * yarn + 60e-6 * uneven,
                    0.70 + 0.20 * yarn + 0.10 * uneven,
                )
            }
            Self::Denim => {
                // Diagonal ribs of the warp, broken up by the pale weft, over uneven yarns.
                let (cols, rows) = (112.0, 112.0);
                let rib = ((u * cols + v * rows) * 0.5).fract();
                let warp = (0.5 - 0.5 * (TAU * rib).cos()).powf(0.7);
                let cross = 0.5 - 0.5 * (TAU * v * rows).cos();
                let slub = tiled_noise(u * 1.0, v * 0.0 + u, 112, 3) * 0.6
                    + tiled_noise(u, v, 40, 5) * 0.4
                    - 0.5;
                let worn = tiled_noise(u, v, 7, 9) - 0.5;
                (
                    130e-6 * warp + 35e-6 * cross,
                    (0.78 - 0.26 * (1.0 - warp) * (1.0 - 0.5 * cross) + 0.18 * slub + 0.10 * worn)
                        .clamp(0.1, 1.0),
                )
            }
        }
    }

    /// Folded edge with two rows of stitches near its inner side.
    fn hem(self, u: f32, v: f32) -> Texel {
        let (mut height, mut shade) = self.weave(u, v * TRIM / TILE);
        for row in [0.70, 0.88] {
            let away = (v - row) * TRIM;
            let groove = (-(away / 0.0008).powi(2)).exp();
            let stitch = smoothstep(0.46, 0.36, ((u * 26.0).fract() - 0.5).abs());
            let thread = stitch * smoothstep(0.00045, 0.00020, away.abs());
            height += 320e-6 * thread - 380e-6 * groove;
            shade *= 1.0 - 0.35 * groove;
            shade += (0.98 - shade) * thread * if self == Self::Denim { 0.9 } else { 0.35 };
        }
        // The seam allowance ends in a small step.
        height -= 260e-6 * smoothstep(0.95, 1.0, v);
        height += 200e-6 * smoothstep(0.0, 0.10, v);
        (height, shade)
    }
}

fn rib(u: f32, v: f32) -> Texel {
    let wave = 0.5 - 0.5 * (TAU * u * 32.0).cos();
    let seam = smoothstep(0.80, 0.90, v);
    let uneven = tiled_noise(u, v * TRIM / TILE, 60, 4) - 0.5;
    let line = (-((v - 0.93) * TRIM / 0.0007).powi(2)).exp();
    (
        420e-6 * wave.powf(0.8) * (1.0 - seam) - 500e-6 * line,
        (0.62 + 0.24 * wave * (1.0 - seam) + 0.10 * seam + 0.10 * uneven) * (1.0 - 0.45 * line),
    )
}

/// Bakes color, normals and roughness of the cloth described by `at`, `u` along and `v` down.
fn bake(rows: usize, texel: [f32; 2], at: impl Fn(f32, f32) -> Texel + Sync) -> SurfaceMaps {
    let mut cloth = vec![(0.0, 0.0); SIZE * rows];
    for_each_chunk(&mut cloth, SIZE, |row, out| {
        let v = (row as f32 + 0.5) / rows as f32;
        for (col, out) in out.iter_mut().enumerate() {
            *out = at((col as f32 + 0.5) / SIZE as f32, v);
        }
    });
    let height = |row: usize, col: usize| cloth[(row % rows) * SIZE + col % SIZE].0;
    let mut color = vec![255; SIZE * rows * 4];
    let mut normal = vec![255; SIZE * rows * 4];
    let mut surface = vec![255; SIZE * rows * 4];
    for_each_chunk(&mut color, SIZE * 4, |row, out| {
        for (col, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let shade = encode_srgb(cloth[row * SIZE + col].1);
            *out = [shade, shade, shade, 255];
        }
    });
    for_each_chunk(&mut normal, SIZE * 4, |row, out| {
        for (col, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let du = height(row, col + 1) - height(row, col + SIZE - 1);
            let dv = height(row + 1, col) - height(row + rows - 1, col);
            let n = Vec3::new(-0.5 * du / texel[0], -0.5 * dv / texel[1], 1.0).normalize();
            let [x, y, z] = (n * 127.5 + Vec3::splat(128.0)).to_array().map(|c| c as u8);
            *out = [x, y, z, 255];
        }
    });
    for_each_chunk(&mut surface, SIZE * 4, |row, out| {
        for (col, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let open = (0.72 + 0.36 * cloth[row * SIZE + col].1).min(1.0);
            *out = [(open * 255.0) as u8, 255, 0, 255];
        }
    });
    let (w, h) = (SIZE as u32, rows as u32);
    let finish = |t: Texture2D| t.with_wrap(TextureWrap::Repeat).with_anisotropy(8);
    SurfaceMaps {
        color: Some(finish(Texture2D::from_rgba8(w, h, color))),
        normal: Some(finish(Texture2D::from_linear_rgba8(w, h, normal))),
        occlusion_roughness: Some(finish(Texture2D::from_linear_rgba8(w, h, surface))),
    }
}

/// Smooth noise in `0.0..=1.0` that repeats after one tile of `cells` cells.
fn tiled_noise(u: f32, v: f32, cells: i32, channel: i32) -> f32 {
    let (x, y) = (u * cells as f32, v * cells as f32);
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (fx, fy) = (ease(x - x.floor()), ease(y - y.floor()));
    let at = |dx: i32, dy: i32| {
        hash(
            (ix + dx).rem_euclid(cells) + 131 * (iy + dy).rem_euclid(cells),
            800 + channel,
        )
    };
    let top = at(0, 0) + (at(1, 0) - at(0, 0)) * fx;
    let low = at(0, 1) + (at(1, 1) - at(0, 1)) * fx;
    top + (low - top) * fy
}
