//! Painted skin: a tint map for lips, brows, lashes, blush and stubble, placed on the actual
//! surface of the sculpted head.
//!
//! Left and right share one half of the map, so it has no seam: `u` is the angle around the
//! head's vertical axis, `0.0` in front and `1.0` behind, and `v` the height.

use std::f32::consts::PI;

use glam::Vec3;
use relic_core::math::{hash, smoothstep};
use relic_core::{MeshData, Texture2D, TextureWrap};

use super::eyes::encode_srgb;
use super::head::EYE_OPENING;
use super::landmarks::Landmarks;
use super::params::{HairStyle, HumanoidBodyParams};
use crate::character::hex_to_linear;
use crate::parallel::for_each_chunk;
use crate::sdf::SdfField;

const SIZE: usize = 512;
/// Height range of the head in the map, relative to the chin.
const LOW: f32 = -0.030;
const HIGH: f32 = 0.240;
/// Share of `v` given to the head; the body gets the rest.
const HEAD_SHARE: f32 = 0.80;
/// Tint of bare skin. Below one, so that detail can also be lighter.
const BARE: f32 = 0.95;

/// Assigns the map coordinates to `body` and paints the map for it.
pub(super) fn paint_skin(
    p: &HumanoidBodyParams,
    lm: &Landmarks,
    field: &SdfField,
    body: &mut MeshData,
) -> Texture2D {
    for v in &mut body.vertices {
        let q = lm.to_face(Vec3::from_array(v.pos));
        let on_head = q.x.abs() < 0.12 && q.y > LOW;
        v.uv = if on_head {
            head_uv(q)
        } else {
            // Same angle as the neck above it, so no triangle sweeps across the map.
            [head_uv(q)[0], HEAD_SHARE + 0.1]
        };
    }

    let surface = HeadSurface::trace(lm, field);
    let paint = Paint::new(p, lm);
    let mut rgba = vec![255; SIZE * SIZE * 4];
    for_each_chunk(&mut rgba, SIZE * 4, |row, texels| {
        let v = (row as f32 + 0.5) / SIZE as f32;
        for (col, texel) in texels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let u = (col as f32 + 0.5) / SIZE as f32;
            let tint = if v < HEAD_SHARE {
                paint.head(surface.point(u, v / HEAD_SHARE))
            } else {
                [BARE; 3]
            };
            let [r, g, b] = tint.map(encode_srgb);
            *texel = [r, g, b, 255];
        }
    });
    Texture2D::from_rgba8(SIZE as u32, SIZE as u32, rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_anisotropy(4)
}

/// Map coordinates of the point `q` in head coordinates.
fn head_uv(q: Vec3) -> [f32; 2] {
    let h = ((q.y - LOW) / (HIGH - LOW)).clamp(0.0, 1.0);
    [q.x.abs().atan2(q.z) / PI, (1.0 - h) * HEAD_SHARE]
}

/// Distance of the skin from the head axis, sampled over the map.
struct HeadSurface {
    radius: Vec<f32>,
}

impl HeadSurface {
    const COLS: usize = 72;
    const ROWS: usize = 96;

    fn trace(lm: &Landmarks, field: &SdfField) -> Self {
        let mut radius = Vec::with_capacity(Self::COLS * Self::ROWS);
        for row in 0..Self::ROWS {
            let h = HIGH - (HIGH - LOW) * row as f32 / (Self::ROWS - 1) as f32;
            for col in 0..Self::COLS {
                let (sin, cos) = (PI * col as f32 / (Self::COLS - 1) as f32).sin_cos();
                let mut r = 0.135;
                for _ in 0..40 {
                    let d = field.eval_near_band(lm.face(sin * r, h, cos * r), 0.03).0 / lm.hs;
                    if d < 0.0004 || r <= 0.0 {
                        break;
                    }
                    r -= d.clamp(0.0005, 0.02);
                }
                radius.push(r.max(0.0));
            }
        }
        Self { radius }
    }

    /// Skin point at `u` around and `v` down the head, in head coordinates.
    fn point(&self, u: f32, v: f32) -> Vec3 {
        let (x, y) = (u * (Self::COLS - 1) as f32, v * (Self::ROWS - 1) as f32);
        let (col, row) = (
            (x as usize).min(Self::COLS - 2),
            (y as usize).min(Self::ROWS - 2),
        );
        let (fx, fy) = (x - col as f32, y - row as f32);
        let at = |c: usize, r: usize| self.radius[r * Self::COLS + c];
        let upper = at(col, row) * (1.0 - fx) + at(col + 1, row) * fx;
        let lower = at(col, row + 1) * (1.0 - fx) + at(col + 1, row + 1) * fx;
        let r = upper * (1.0 - fy) + lower * fy;
        let (sin, cos) = (PI * u).sin_cos();
        Vec3::new(sin * r, HIGH - (HIGH - LOW) * v, cos * r)
    }
}

/// Height of the hairline over the chin at `angle` around the head (`0.0` in front).
pub(super) fn hairline(angle: f32) -> f32 {
    const LINE: [[f32; 2]; 11] = [
        [0.00, 0.1870],
        [0.45, 0.1860],
        [0.80, 0.1740],
        [1.00, 0.1560],
        [1.18, 0.1280],
        [1.30, 0.1130],
        [1.42, 0.1290],
        [1.86, 0.1290],
        [2.02, 0.0800],
        [2.40, 0.0480],
        [PI, 0.0400],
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

/// The marks of one face.
struct Paint {
    fem: f32,
    aged: f32,
    lip: f32,
    /// Hair color relative to the skin, capped at bare skin.
    hair: [f32; 3],
    /// Darkening of the scalp by hair roots.
    roots: f32,
}

impl Paint {
    fn new(p: &HumanoidBodyParams, lm: &Landmarks) -> Self {
        let (skin, hair) = (
            hex_to_linear(p.skin_hex),
            hex_to_linear(super::hair::grayed(p)),
        );
        Self {
            fem: lm.shape.fem,
            aged: lm.shape.aged,
            lip: 0.80 + 0.45 * p.lip_fullness + 0.08 * lm.shape.fem - 0.25 * lm.shape.aged,
            hair: [0, 1, 2].map(|c| (hair[c] / skin[c].max(0.01)).clamp(0.02, 1.0) * BARE),
            roots: match p.hair {
                HairStyle::Bald => 0.10,
                HairStyle::Buzz => 0.75,
                _ => 0.90,
            },
        }
    }

    /// Tint at the skin point `q` in head coordinates.
    fn head(&self, q: Vec3) -> [f32; 3] {
        let (x, h) = (q.x, q.y);
        let front = smoothstep(0.02, 0.05, q.z);
        let blob =
            |cx: f32, ch: f32, r: f32| (-((x - cx).powi(2) + (h - ch).powi(2)) / (r * r)).exp();
        let mut tint = [BARE; 3];
        let mut mul = |amount: f32, by: [f32; 3]| {
            for (t, k) in tint.iter_mut().zip(by) {
                *t *= 1.0 + (k - 1.0) * amount.clamp(0.0, 1.0);
            }
        };

        // Uneven pigment, more so with age.
        let mottle = noise(q * 140.0) * 0.6 + noise(q * 420.0) * 0.4;
        // The body below the map is plain, so the detail fades out towards it.
        mul(
            mottle * smoothstep(LOW + 0.002, LOW + 0.030, h),
            [0.965, 0.93, 0.92],
        );
        mul(
            self.aged * smoothstep(0.70, 0.82, noise(q * 95.0)),
            [0.78, 0.68, 0.60],
        );
        // Blood close to the surface: cheeks, nose, ears, chin.
        let ear = smoothstep(0.068, 0.076, x) * smoothstep(0.030, 0.010, q.z.abs());
        mul(front * 0.75 * blob(0.036, 0.076, 0.018), [1.0, 0.84, 0.82]);
        mul(front * 0.80 * blob(0.0, 0.078, 0.012), [1.0, 0.82, 0.80]);
        mul(front * 0.40 * blob(0.0, 0.015, 0.014), [1.0, 0.88, 0.86]);
        mul(0.70 * ear, [1.0, 0.80, 0.77]);
        // Thin skin around the eyes.
        mul(
            front * 0.8 * blob(0.0305, 0.1130, 0.017),
            [0.90, 0.83, 0.85],
        );

        self.age_lines(q, front, &mut mul);
        self.beard(q, &mut mul);
        self.lips(x, h, front, &mut mul);
        self.brow(q, front, &mut mul);
        self.lashes(x, h, front, &mut mul);

        let scalp = smoothstep(0.001, 0.010, above_hairline(q));
        let grain = 0.75 + 0.5 * noise(q * 900.0);
        mul(scalp * self.roots * grain, self.hair);
        tint
    }

    fn age_lines(&self, q: Vec3, front: f32, mul: &mut impl FnMut(f32, [f32; 3])) {
        let (x, h) = (q.x, q.y);
        const SHADE: [f32; 3] = [0.72, 0.62, 0.58];
        // From the wing of the nose to the corner of the mouth.
        let t = ((0.076 - h) / 0.030).clamp(0.0, 1.0);
        let fold = (x - (0.0165 + 0.0145 * t)).powi(2) + (h - (0.076 - 0.030 * t)).powi(2);
        mul(
            front * (0.12 + 0.55 * self.aged) * (-fold / 0.0016_f32.powi(2)).exp(),
            SHADE,
        );
        if self.aged > 0.05 {
            let brow = smoothstep(0.146, 0.152, h)
                * smoothstep(0.180, 0.172, h)
                * smoothstep(0.050, 0.025, x);
            let line = ((h + 0.0012 * (x * 160.0).sin()) * 900.0).sin();
            mul(
                front * self.aged * 0.55 * brow * smoothstep(0.80, 1.0, line),
                SHADE,
            );
            let feet = smoothstep(0.049, 0.053, x) * smoothstep(0.064, 0.056, x);
            let rays = ((h - 0.1165) / (x - 0.040).max(0.004) * 9.0).cos();
            mul(
                front
                    * self.aged
                    * 0.50
                    * feet
                    * smoothstep(0.75, 1.0, rays)
                    * smoothstep(0.014, 0.008, (h - 0.1165).abs()),
                SHADE,
            );
        }
    }

    fn beard(&self, q: Vec3, mul: &mut impl FnMut(f32, [f32; 3])) {
        let (x, h) = (q.x, q.y);
        let grows = smoothstep(0.55, 0.15, self.fem);
        let cheek = 0.048 + 0.55 * (x - 0.030).max(0.0);
        let jaw = smoothstep(cheek + 0.012, cheek - 0.006, h) * smoothstep(-0.028, -0.008, h);
        let lip = smoothstep(0.034, 0.024, x) * smoothstep(0.068, 0.062, h);
        let area = jaw.max(lip) * smoothstep(-0.012, 0.020, q.z);
        let hairs = 0.45 + 0.75 * noise(q * 1500.0);
        let cool = [0, 1, 2].map(|c| 0.45 * self.hair[c] + 0.55 * [0.80, 0.84, 0.88][c]);
        mul(0.34 * grows * area * hairs, cool);
    }

    fn lips(&self, x: f32, h: f32, front: f32, mul: &mut impl FnMut(f32, [f32; 3])) {
        let arch = |half: f32, power: f32| (1.0 - (x / half).powi(2)).max(0.0).powf(power);
        let bow = 1.0 - 0.22 * (-(x / 0.0032).powi(2)).exp();
        let top = 0.0476 + 0.0072 * self.lip * arch(0.0255, 0.9) * bow;
        let bottom = 0.0476 - 0.0086 * self.lip * arch(0.0235, 0.7);
        let inside = (top - h).min(h - bottom).min(0.0250 - x);
        let edge = 0.0009;
        let red = [
            0.80 - 0.04 * self.fem,
            0.50 - 0.07 * self.fem,
            0.49 - 0.04 * self.fem,
        ];
        mul(front * smoothstep(-edge, edge, inside), red);
        let parting = (h - 0.0476).abs().max((x - 0.0245).max(0.0));
        mul(
            front * 0.85 * smoothstep(0.0012, 0.0003, parting),
            [0.34, 0.22, 0.22],
        );
    }

    fn brow(&self, q: Vec3, front: f32, mul: &mut impl FnMut(f32, [f32; 3])) {
        let t = (q.x - 0.0125) / 0.0370;
        if !(-0.05..=1.05).contains(&t) {
            return;
        }
        let masc = 1.0 - self.fem;
        let center = 0.1345 - 0.0010 * masc + (0.0040 + 0.0025 * self.fem) * (t * 2.15).sin();
        let half = (0.0032 + 0.0012 * masc) * (1.0 - 0.72 * t.max(0.0)) + 0.0004;
        let body = smoothstep(half, half * 0.35, (q.y - center).abs())
            * smoothstep(-0.05, 0.08, t)
            * smoothstep(1.05, 0.88, t);
        // Hairs lean outwards.
        let hairs = noise(Vec3::new(
            (q.x - 0.6 * (q.y - center)) * 1500.0,
            q.y * 260.0,
            0.0,
        ));
        mul(front * body * (0.55 + 0.65 * hairs), self.hair);
    }

    fn lashes(&self, x: f32, h: f32, front: f32, mul: &mut impl FnMut(f32, [f32; 3])) {
        let (dx, dy) = (x - 0.0319, h - 0.1163);
        let (dx, dy) = (dx + 0.06 * dy, dy - 0.06 * dx);
        let [w, t] = EYE_OPENING;
        let ring = ((dx / w).powi(2) + (dy / t).powi(2)).sqrt();
        let upper = smoothstep(-0.0010, 0.0012, dy) * smoothstep(-0.95 * w, -0.55 * w, dx);
        let line = smoothstep(1.42, 1.12, ring);
        let strength = upper * (0.85 + 0.12 * self.fem) + (1.0 - upper) * 0.30;
        let rim = smoothstep(0.80, 1.0, ring);
        mul(front * line * rim * strength, [0.16, 0.12, 0.11]);
        // The wet pink corners behind the lids.
        mul(front * (1.0 - rim), [0.95, 0.62, 0.58]);
    }
}

/// Smooth value noise in `0.0..=1.0`.
pub(super) fn noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (x, y, z) = (cell.x as i32, cell.y as i32, cell.z as i32);
    let at = |dx: i32, dy: i32, dz: i32| hash((x + dx) * 7 + (y + dy) * 157, (z + dz) * 13);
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
