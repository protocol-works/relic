//! Painted skin of the head: color, normals, and occlusion with roughness, placed on the actual
//! surface of the sculpted head.
//!
//! Left and right share one half of the map, so it has no seam: `u` runs around the head's
//! vertical axis from the front to the back, closer spaced in front, and `v` down the height. The
//! rows are cones rather than planes, so that the undersides of nose and chin get their share.

mod face_paint;

use std::f32::consts::PI;

use glam::Vec3;
use relic_core::math::smoothstep;
use relic_core::{MeshData, Texture2D, TextureWrap};

use super::eyes::encode_srgb;
use super::landmarks::Landmarks;
use super::params::HumanoidBodyParams;
use crate::character::SurfaceMaps;
use crate::parallel::for_each_chunk;
use crate::sdf::SdfField;

pub(super) use face_paint::brow_line;

use face_paint::Paint;

const WIDTH: usize = 1024;
const HEIGHT: usize = 1536;
/// Height range of the head in the map, relative to the chin.
const LOW: f32 = -0.030;
const HIGH: f32 = 0.240;
const NECK_RADIUS: f32 = 0.058;
/// Share of `v` given to the head; the body gets the rest.
const HEAD_SHARE: f32 = 0.95;
/// Tint of bare skin. Below one, so that detail can also be lighter.
const BARE: f32 = 0.92;
/// Share of the map that is spaced evenly around the head; the rest crowds towards the front.
const EVEN: f32 = 0.42;
/// Roughness of bare skin relative to the material, out of 255.
const BARE_ROUGHNESS: f32 = 0.86;

/// What the painter decides about one point of skin.
#[derive(Clone, Copy)]
struct Texel {
    tint: [f32; 3],
    roughness: f32,
    /// Relief too fine for the mesh, in meters.
    relief: f32,
}

impl Texel {
    const PLAIN: Self = Self {
        tint: [BARE; 3],
        roughness: BARE_ROUGHNESS,
        relief: 0.0,
    };

    /// Multiplies the tint by `by`, faded in by `amount`.
    fn tone(&mut self, amount: f32, by: [f32; 3]) {
        let amount = amount.clamp(0.0, 1.0);
        for (t, k) in self.tint.iter_mut().zip(by) {
            *t *= 1.0 + (k - 1.0) * amount;
        }
    }
}

/// Assigns the coordinates of the maps of [`paint_skin`] to `body`.
pub(super) fn unwrap_skin(lm: &Landmarks, body: &mut MeshData) {
    for v in &mut body.vertices {
        let q = lm.to_face(Vec3::from_array(v.pos));
        v.uv = if slant(q) > LOW {
            head_uv(q)
        } else {
            // Keeps running down the body: a constant would leave the normal map without a frame.
            let down = ((LOW - slant(q)) / 1.9).clamp(0.0, 1.0);
            [head_uv(q)[0], HEAD_SHARE + 0.010 + 0.035 * down]
        };
    }
}

/// Paints the maps of the skin sculpted in `field`.
pub(super) fn paint_skin(p: &HumanoidBodyParams, lm: &Landmarks, field: &SdfField) -> SurfaceMaps {
    let surface = HeadSurface::trace(lm, field);
    let paint = Paint::new(p, lm);
    let mut texels = vec![Texel::PLAIN; WIDTH * HEIGHT];
    let mut spots = vec![Spot::default(); WIDTH * HEIGHT];
    let head_rows = (HEIGHT as f32 * HEAD_SHARE) as usize;
    for_each_chunk(&mut spots[..head_rows * WIDTH], WIDTH, |row, spots| {
        let v = (row as f32 + 0.5) / head_rows as f32;
        for (col, spot) in spots.iter_mut().enumerate() {
            *spot = surface.at((col as f32 + 0.5) / WIDTH as f32, v);
        }
    });
    for_each_chunk(&mut texels[..head_rows * WIDTH], WIDTH, |row, texels| {
        for (texel, spot) in texels.iter_mut().zip(&spots[row * WIDTH..]) {
            *texel = paint.head(spot.point);
        }
    });

    let mut color = vec![255; WIDTH * HEIGHT * 4];
    for_each_chunk(&mut color, WIDTH * 4, |row, out| {
        for (out, t) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&texels[row * WIDTH..])
        {
            let [r, g, b] = t.tint.map(encode_srgb);
            *out = [r, g, b, 255];
        }
    });
    let mut surface_map = vec![255; WIDTH * HEIGHT * 4];
    for_each_chunk(&mut surface_map, WIDTH * 4, |row, out| {
        let row = row * WIDTH;
        for (i, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (t, spot) = (&texels[row + i], &spots[row + i]);
            let on_head = smoothstep(LOW, LOW + 0.03, spot.point.y);
            let on_head = if row < head_rows * WIDTH {
                on_head
            } else {
                0.0
            };
            let open = 1.0 + (spot.open - 1.0) * on_head;
            *out = [byte(open), byte(t.roughness), 0, 255];
        }
    });
    let mut normal = vec![255; WIDTH * HEIGHT * 4];
    for_each_chunk(&mut normal, WIDTH * 4, |row, out| {
        for (col, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // Slope between the neighbors, over the distance they are apart on the skin.
            let slope = |a: usize, b: usize| {
                let run = spots[a].point.distance(spots[b].point);
                if run > 1e-7 {
                    (texels[b].relief - texels[a].relief) / run
                } else {
                    0.0
                }
            };
            let at = row * WIDTH + col;
            let n = if row + 1 < head_rows && row > 0 {
                let du = slope(at - usize::from(col > 0), at + usize::from(col + 1 < WIDTH));
                let dv = slope(at - WIDTH, at + WIDTH);
                Vec3::new(-du, -dv, 1.0).normalize()
            } else {
                Vec3::Z
            };
            let [x, y, z] = (n * 0.5 + Vec3::splat(0.5)).to_array().map(byte);
            *out = [x, y, z, 255];
        }
    });

    let (width, height) = (WIDTH as u32, HEIGHT as u32);
    let finish = |t: Texture2D| t.with_wrap(TextureWrap::ClampToEdge).with_anisotropy(4);
    SurfaceMaps {
        color: Some(finish(Texture2D::from_rgba8(width, height, color))),
        normal: Some(finish(Texture2D::from_linear_rgba8(width, height, normal))),
        occlusion_roughness: Some(finish(Texture2D::from_linear_rgba8(
            width,
            height,
            surface_map,
        ))),
    }
}

fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Angle around the head at the map coordinate `u`.
fn angle_of(u: f32) -> f32 {
    PI * u * (EVEN + (1.0 - EVEN) * u)
}

/// How much a row of the map drops per distance from the head axis at height `h`.
fn drop_at(h: f32) -> f32 {
    0.40 * (1.0 - smoothstep(0.085, 0.200, h))
}

/// Height of the row through `q`, where it crosses the mean radius of the neck.
fn slant(q: Vec3) -> f32 {
    q.y + drop_at(q.y) * (q.x.hypot(q.z).min(0.13) - NECK_RADIUS)
}

/// Inverse of [`slant`] at the radius `r`.
fn height_of(row: f32, r: f32) -> f32 {
    let mut h = row;
    for _ in 0..8 {
        h = row - drop_at(h) * (r - NECK_RADIUS);
    }
    h
}

/// Map coordinates of the point `q` in head coordinates.
fn head_uv(q: Vec3) -> [f32; 2] {
    let h = ((slant(q) - LOW) / (HIGH - LOW)).clamp(0.0, 1.0);
    let turn = q.x.abs().atan2(q.z) / PI;
    let curl = 1.0 - EVEN;
    let u = ((EVEN * EVEN + 4.0 * curl * turn).sqrt() - EVEN) / (2.0 * curl);
    [u, (1.0 - h) * HEAD_SHARE]
}

/// One point of the traced head.
#[derive(Clone, Copy, Debug, Default)]
struct Spot {
    /// Position in head coordinates.
    point: Vec3,
    /// Share of the surroundings that is open, `1.0` in the open and `0.0` in a deep crease.
    open: f32,
}

/// Skin of the head, sampled over the map.
struct HeadSurface {
    /// Distance from the head axis, and openness.
    samples: Vec<[f32; 2]>,
}

impl HeadSurface {
    const COLS: usize = 161;
    const ROWS: usize = 221;

    fn trace(lm: &Landmarks, field: &SdfField) -> Self {
        let mut samples = vec![[0.0; 2]; Self::COLS * Self::ROWS];
        for_each_chunk(&mut samples, Self::COLS, |row, out| {
            let slant = HIGH - (HIGH - LOW) * row as f32 / (Self::ROWS - 1) as f32;
            let mut start = 0.135;
            for (col, out) in out.iter_mut().enumerate() {
                let angle = angle_of(col as f32 / (Self::COLS - 1) as f32);
                let (sin, cos) = angle.sin_cos();
                let at = |r: f32| lm.face(sin * r, height_of(slant, r), cos * r);
                let depth = |r: f32| field.eval_near_band(at(r), 0.03).0 / lm.hs;
                let (mut r, mut outside) = (start, start);
                for _ in 0..160 {
                    let d = depth(r);
                    if d < 0.0 || r <= 0.0 {
                        break;
                    }
                    outside = r;
                    r -= (0.7 * d).clamp(0.0004, 0.02);
                }
                // The last step may have gone too far where the surface is nearly along the ray.
                let mut r = r.max(0.0);
                for _ in 0..6 {
                    let middle = 0.5 * (r + outside);
                    if depth(middle) < 0.0 {
                        r = middle;
                    } else {
                        outside = middle;
                    }
                }
                // The next column starts near this one, but clear of an ear or a nose.
                start = (r + 0.035).min(0.135);
                *out = [r, openness(field, at(r), lm.hs)];
            }
        });
        let mut surface = Self { samples };
        surface.soften();
        surface
    }

    /// Blurs the occlusion: rays that graze the underside of the chin hit it unevenly.
    fn soften(&mut self) {
        for _ in 0..2 {
            for step in [1, Self::COLS] {
                let before: Vec<f32> = self.samples.iter().map(|s| s[1]).collect();
                for i in step..self.samples.len() - step {
                    self.samples[i][1] =
                        0.25 * before[i - step] + 0.5 * before[i] + 0.25 * before[i + step];
                }
            }
        }
    }

    /// The skin at `u` around and `v` down the head.
    fn at(&self, u: f32, v: f32) -> Spot {
        let (x, y) = (u * (Self::COLS - 1) as f32, v * (Self::ROWS - 1) as f32);
        let (col, row) = (
            (x as usize).min(Self::COLS - 2),
            (y as usize).min(Self::ROWS - 2),
        );
        let (fx, fy) = (x - col as f32, y - row as f32);
        let mix = |c: usize| {
            let at = |c: usize, r: usize, k: usize| self.samples[r * Self::COLS + c][k];
            let upper = at(col, row, c) * (1.0 - fx) + at(col + 1, row, c) * fx;
            let lower = at(col, row + 1, c) * (1.0 - fx) + at(col + 1, row + 1, c) * fx;
            upper * (1.0 - fy) + lower * fy
        };
        let r = mix(0);
        let (sin, cos) = angle_of(u).sin_cos();
        Spot {
            point: Vec3::new(sin * r, height_of(HIGH - (HIGH - LOW) * v, r), cos * r),
            open: mix(1),
        }
    }
}

/// Ambient light that reaches `p`: how much farther than expected the surface is along the
/// normal, at a few distances (Evans, *Fast Approximations for Global Illumination*, 2006).
fn openness(field: &SdfField, p: Vec3, hs: f32) -> f32 {
    let n = field.normal_at(p, 0.0010 * hs);
    let mut closed = 0.0;
    for (reach, weight) in [(0.0025, 0.22), (0.006, 0.30), (0.014, 0.32), (0.030, 0.26)] {
        let reach = reach * hs;
        let free = field
            .eval_near_band(p + n * reach, 2.0 * reach)
            .0
            .min(reach);
        closed += weight * (1.0 - (free / reach).max(0.0));
    }
    (1.0 - 0.95 * closed).clamp(0.15, 1.0)
}

/// Height of the hairline over the chin at `angle` around the head (`0.0` in front).
pub(super) fn hairline(angle: f32) -> f32 {
    const LINE: [[f32; 2]; 11] = [
        [0.00, 0.1870],
        [0.45, 0.1880],
        [0.72, 0.1790],
        [0.90, 0.1600],
        [1.12, 0.1330],
        [1.30, 0.1050],
        [1.46, 0.1290],
        [1.90, 0.1290],
        [2.06, 0.0800],
        [2.40, 0.0420],
        [PI, 0.0300],
    ];
    let hi = LINE
        .partition_point(|[a, _]| *a <= angle)
        .clamp(1, LINE.len() - 1);
    let ([a0, h0], [a1, h1]) = (LINE[hi - 1], LINE[hi]);
    h0 + (h1 - h0) * smoothstep(a0, a1, angle)
}

/// Signed height of head point `q` above the hairline.
pub(super) fn above_hairline(q: Vec3) -> f32 {
    q.y - hairline(q.x.abs().atan2(q.z))
}

/// Smooth value noise in `0.0..=1.0`.
pub(super) fn noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (x, y, z) = (cell.x as i32, cell.y as i32, cell.z as i32);
    let at = |dx: i32, dy: i32, dz: i32| scramble(x + dx, y + dy, z + dz);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let layer = |dz: i32| {
        mix(
            mix(at(0, 0, dz), at(1, 0, dz), f.x),
            mix(at(0, 1, dz), at(1, 1, dz), f.x),
            f.y,
        )
    };
    mix(layer(0), layer(1), f.z)
}

/// Uniform value in `0.0..1.0` of an integer cell.
///
/// Integer mixing: the sine hash of `relic_core` repeats visibly over the many cells of a map.
pub(super) fn scramble(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(0x8da6_b343)
        .wrapping_add((y as u32).wrapping_mul(0xd816_3841))
        .wrapping_add((z as u32).wrapping_mul(0xcb1a_b31f));
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1 << 24) as f32
}

/// Distances to the closest and second closest of scattered points, one per unit cell.
fn cells(x: f32, y: f32, seed: i32) -> [f32; 2] {
    let (cx, cy) = (x.floor() as i32, y.floor() as i32);
    let mut best = [f32::INFINITY; 2];
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (ix, iy) = (cx + dx, cy + dy);
            let px = ix as f32 + scramble(ix, iy, seed);
            let py = iy as f32 + scramble(ix, iy, seed + 1);
            let d = (px - x).hypot(py - y);
            if d < best[0] {
                best = [d, best[0]];
            } else if d < best[1] {
                best[1] = d;
            }
        }
    }
    best
}
