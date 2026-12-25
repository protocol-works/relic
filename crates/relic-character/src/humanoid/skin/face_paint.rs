//! The marks of one face: pigment, blood, pores, wrinkles, lips, lids, brows and stubble.

use glam::{Vec2, Vec3};
use relic_core::math::smoothstep;

use super::noise::{Cells, Noise, noise};
use super::{BARE, LOW, Texel, hairline};
use crate::character::hex_to_linear;
use crate::humanoid::hair::grayed;
use crate::humanoid::head::{EYE_OPENING_AT, EYE_TILT, eye_opening, lip_fullness};
use crate::humanoid::landmarks::Landmarks;
use crate::humanoid::params::{HairStyle, HumanoidBodyParams};

/// Outline of the lips on one side in millimeters: `[x, height over the chin]`.
const LIP_TOP: [[f32; 2]; 6] = [
    [0.0, 53.6],
    [4.8, 55.2],
    [10.4, 53.6],
    [16.5, 51.0],
    [20.9, 48.6],
    [23.5, 46.9],
];
const LIP_BOTTOM: [[f32; 2]; 6] = [
    [0.0, 38.8],
    [5.2, 38.6],
    [11.3, 40.2],
    [16.5, 42.8],
    [20.9, 45.4],
    [23.5, 46.6],
];
/// Height where the lips meet, in millimeters over the chin.
const LIP_LINE: f32 = 47.0;

/// The noise in the marks of a face, kept from one texel of a row to the next.
#[derive(Clone)]
pub(super) struct Brush {
    pigment: [Noise; 3],
    blotches: Noise,
    freckles: Cells,
    freckled: Noise,
    spots: Noise,
    oil: Noise,
    pores: Cells,
    lines: Noise,
    bumps: Noise,
    waver: Noise,
    /// One for each line on the forehead.
    broken: [Noise; 4],
    beard: Noise,
    stubble: Cells,
    lips: [Noise; 4],
    scalp: Noise,
}

impl Brush {
    pub(super) fn new() -> Self {
        Self {
            pigment: Default::default(),
            blotches: Noise::default(),
            freckles: Cells::new(11),
            freckled: Noise::default(),
            spots: Noise::default(),
            oil: Noise::default(),
            pores: Cells::new(3),
            lines: Noise::default(),
            bumps: Noise::default(),
            waver: Noise::default(),
            broken: Default::default(),
            beard: Noise::default(),
            stubble: Cells::new(21),
            lips: Default::default(),
            scalp: Noise::default(),
        }
    }
}

/// `exp(-x)`, without the work where that is too small for a float.
fn fade(x: f32) -> f32 {
    if x > 104.0 { 0.0 } else { (-x).exp() }
}

/// [`fade`] for the amount of a [`Texel::tone`], which has no effect once it is this small.
fn fade_tone(x: f32) -> f32 {
    if x > 20.0 { 0.0 } else { (-x).exp() }
}

/// The marks of one face.
pub(super) struct Paint {
    fem: f32,
    aged: f32,
    lip: f32,
    /// Hair color relative to the skin, capped at bare skin.
    hair: [f32; 3],
    /// Darkening of the scalp by hair roots.
    roots: f32,
    /// Whether hair grows down in front of the ear.
    sideburns: bool,
    /// How strongly blood shows: less through dark skin.
    flush: f32,
    eye: Vec3,
    /// See [`eye_opening`].
    opening: Vec3,
}

impl Paint {
    pub(super) fn new(p: &HumanoidBodyParams, lm: &Landmarks) -> Self {
        let (skin, hair) = (hex_to_linear(p.skin_hex), hex_to_linear(grayed(p)));
        let light = (skin[1] / 0.30).clamp(0.0, 1.0);
        Self {
            fem: lm.shape.fem,
            aged: lm.shape.aged,
            lip: lip_fullness(p, lm),
            hair: [0, 1, 2].map(|c| (hair[c] / skin[c].max(0.01)).clamp(0.02, 1.0)),
            roots: match p.hair {
                HairStyle::Bald => 0.0,
                HairStyle::Buzz => 0.80,
                _ => 0.92,
            },
            sideburns: matches!(p.hair, HairStyle::Short | HairStyle::Buzz),
            flush: 0.45 + 0.55 * light,
            eye: lm.to_face(lm.eyes[1]),
            opening: eye_opening(lm),
        }
    }

    /// Color, roughness and fine relief of the skin point `q` in head coordinates.
    pub(super) fn head(&self, q: Vec3, brush: &mut Brush) -> Texel {
        let q = Vec3::new(q.x.abs(), q.y, q.z);
        let turn = q.x.atan2(q.z);
        let mut t = Texel::PLAIN;
        let front = smoothstep(0.02, 0.05, q.z);
        // The body below the map is plain, so the detail fades out towards it.
        let here = smoothstep(LOW + 0.002, LOW + 0.030, q.y);
        self.complexion(q, front, here, brush, &mut t);
        self.pores(q, turn, front, here, brush, &mut t);
        self.wrinkles(q, front, brush, &mut t);
        self.stubble(q, turn, brush, &mut t);
        if front > 0.0 {
            self.lips(q, front, brush, &mut t);
            self.lids(q, front, &mut t);
            self.brow(q, front, &mut t);
        }
        let mut scalp = smoothstep(0.001, 0.012, q.y - hairline(turn));
        if !self.sideburns {
            scalp *= smoothstep(0.128, 0.150, q.y).max(smoothstep(0.0, -0.012, q.z));
        }
        if scalp > 0.0 {
            let grain = 0.86 + 0.28 * brush.scalp.at(q * 1400.0);
            t.tone(scalp * self.roots * grain, self.hair);
            t.roughness += scalp * 0.10;
        }
        t
    }

    fn complexion(&self, q: Vec3, front: f32, here: f32, brush: &mut Brush, t: &mut Texel) {
        let (x, h) = (q.x, q.y);
        // How far out of an ellipse, for the logarithm of a soft blob.
        let out =
            |cx: f32, ch: f32, rx: f32, ry: f32| ((x - cx) / rx).powi(2) + ((h - ch) / ry).powi(2);
        let blob = |cx: f32, ch: f32, rx: f32, ry: f32| fade_tone(out(cx, ch, rx, ry));
        // Uneven pigment at three scales.
        let [coarse, medium, fine] = &mut brush.pigment;
        let patches = coarse.at(q * 60.0) + 0.6 * medium.at(q * 150.0) + 0.4 * fine.at(q * 420.0);
        t.tone(here * patches * 0.5, [0.95, 0.88, 0.86]);
        if front > 0.0 {
            // Forehead and temples are yellower, the lower face cooler.
            t.tone(
                here * smoothstep(0.128, 0.150, h) * front,
                [0.985, 0.985, 0.93],
            );
            // Blood close to the surface: cheeks, nose, ears, chin. It gathers in blotches.
            let uneven = brush.blotches.at(q * 190.0 + Vec3::splat(7.0));
            let blotch = self.flush * (0.65 + 0.7 * uneven);
            t.tone(
                front * blotch * 0.85 * blob(0.040, 0.080, 0.021, 0.018),
                [1.0, 0.80, 0.78],
            );
            t.tone(
                front * blotch * 0.95 * blob(0.004, 0.081, 0.015, 0.011),
                [1.0, 0.76, 0.74],
            );
            t.tone(
                front * blotch * 0.45 * blob(0.0, 0.017, 0.015, 0.012),
                [1.0, 0.85, 0.83],
            );
        }
        let ear = smoothstep(0.068, 0.076, x) * smoothstep(0.034, 0.012, (q.z + 0.006).abs());
        t.tone(self.flush * 0.85 * ear, [1.0, 0.76, 0.73]);
        if front > 0.0 {
            // Thin skin around the eyes lets the veins through.
            t.tone(
                front * blob(0.0290, 0.1060, 0.015, 0.0065) * (0.55 + 0.25 * self.aged),
                [0.86, 0.76, 0.80],
            );
            t.tone(
                front * 0.50 * blob(0.0175, 0.1170, 0.0060, 0.0090),
                [0.86, 0.74, 0.76],
            );
        }
        // Freckles, and the spots of old age.
        let freckled = smoothstep(0.55, 0.75, brush.freckled.at(q * 70.0));
        if freckled > 0.0 {
            let [d, _] = brush.freckles.at(x * 330.0 + q.z * 210.0, h * 330.0);
            let freckle = smoothstep(0.24, 0.05, d) * freckled;
            t.tone(here * freckle * 0.35 * self.flush, [0.80, 0.68, 0.60]);
        }
        if self.aged > 0.0 {
            t.tone(
                here * self.aged * smoothstep(0.70, 0.82, brush.spots.at(q * 95.0)),
                [0.80, 0.70, 0.62],
            );
        }
        // Oily in the middle of the face, dry on the cheeks and the neck.
        let oily = if front > 0.0 {
            front
                * (fade(out(0.0, 0.158, 0.034, 0.018))
                    + fade(out(0.0, 0.090, 0.013, 0.022))
                    + 0.6 * fade(out(0.0, 0.016, 0.014, 0.010)))
                .min(1.0)
        } else {
            0.0
        };
        t.roughness +=
            0.08 * (brush.oil.at(q * 230.0) - 0.5) - 0.15 * oily * (1.0 - 0.5 * self.aged);
    }

    /// Pores and the fine lines between them.
    fn pores(&self, q: Vec3, turn: f32, front: f32, here: f32, brush: &mut Brush, t: &mut Texel) {
        let (x, h) = (q.x, q.y);
        // Coordinates along the skin, close enough at this scale.
        let (a, b) = (turn * 0.088, h);
        let nose = front
            * smoothstep(0.026, 0.012, x)
            * smoothstep(0.108, 0.092, h)
            * smoothstep(0.066, 0.074, h);
        let cheek = front
            * smoothstep(0.060, 0.040, x)
            * smoothstep(0.104, 0.094, h)
            * smoothstep(0.050, 0.066, h);
        let forehead = front * smoothstep(0.140, 0.150, h);
        let [d, second] = brush.pores.at(a * 760.0, b * 760.0);
        let pore = smoothstep(0.42, 0.08, d);
        let deep = here * (0.35 + 0.75 * nose + 0.50 * cheek + 0.15 * forehead);
        t.relief -= 46e-6 * deep * pore;
        t.tone(0.32 * deep * pore, [0.86, 0.72, 0.66]);
        // Polygonal lines of the skin's surface.
        let line = smoothstep(0.16, 0.0, second - d);
        t.relief -= 16e-6 * here * line;
        t.relief += 26e-6 * here * (brush.lines.at(Vec3::new(a, b, 0.0) * 1500.0) - 0.5);
        t.relief += 90e-6 * here * (brush.bumps.at(q * 240.0) - 0.5);
    }

    fn wrinkles(&self, q: Vec3, front: f32, brush: &mut Brush, t: &mut Texel) {
        if front <= 0.0 {
            return;
        }
        let (x, h) = (q.x, q.y);
        const SHADE: [f32; 3] = [0.76, 0.62, 0.57];
        let mut line = |strength: f32, depth: f32| {
            t.relief -= depth * strength;
            t.tone(front * strength * 0.55, SHADE);
        };
        // Horizontal lines on the forehead: faint in everybody.
        let across = smoothstep(0.052, 0.030, x);
        if across > 0.0 {
            let waver = 0.0022 * (brush.waver.at(Vec3::new(x * 55.0, h * 30.0, 2.0)) - 0.5);
            let lines = [(0.1500, 0.8), (0.1585, 1.0), (0.1675, 0.8), (0.1755, 0.4)];
            for ((at, share), broken) in lines.into_iter().zip(&mut brush.broken) {
                let d = (h - at - waver - 0.010 * (x - 0.02).max(0.0)) / 0.0010;
                let near = fade(d * d);
                if near > 0.0 {
                    let broken = broken.at(Vec3::new(x * 90.0, at * 900.0, 4.0));
                    let broken = smoothstep(0.25, 0.60, broken);
                    line(
                        across * broken * share * (0.10 + 0.95 * self.aged) * near,
                        300e-6,
                    );
                }
            }
        }
        // Frown lines between the brows.
        let d = (x - 0.0068 - 0.10 * (h - 0.136)) / 0.0010;
        let tall = smoothstep(0.124, 0.130, h) * smoothstep(0.150, 0.142, h);
        line(tall * (0.10 + 0.80 * self.aged) * fade(d * d), 300e-6);
        // Rays from the outer corner of the eye.
        let from = Vec2::new(x - 0.0440, h - 0.1165);
        let reach = from.length();
        if from.x > 0.0 && reach < 0.022 {
            let fan = (from.y / from.x.max(1e-4)).atan();
            let ray = (fan * 7.5 + 0.8 * noise(Vec3::new(reach * 300.0, 0.0, 5.0))).cos();
            let along = smoothstep(0.003, 0.006, reach) * smoothstep(0.022, 0.012, reach);
            line(
                along * smoothstep(0.86, 1.0, ray) * (0.05 + 0.95 * self.aged),
                260e-6,
            );
        }
        // Creases below the eye follow the lid.
        for (drop, share) in [(0.0070, 0.7), (0.0100, 1.0), (0.0135, 0.6)] {
            let dx = (x - self.eye.x) / 0.017;
            let sag = self.eye.y - 0.0010 - drop * (1.0 - 0.55 * dx * dx);
            let d = (h - sag) / 0.0007;
            let within = smoothstep(1.0, 0.6, dx.abs());
            line(
                within * share * (0.18 + 0.75 * self.aged) * fade(d * d),
                150e-6,
            );
        }
    }

    /// Shadow of the beard below the skin and the cut hairs that stand out of it.
    fn stubble(&self, q: Vec3, turn: f32, brush: &mut Brush, t: &mut Texel) {
        let grows = smoothstep(0.50, 0.12, self.fem);
        if grows <= 0.0 {
            return;
        }
        let (x, h) = (q.x, q.y);
        let cheek = 0.050 + 0.62 * (x - 0.030).max(0.0);
        let jaw = smoothstep(cheek + 0.014, cheek - 0.010, h)
            * smoothstep(-0.028, -0.004, h)
            * smoothstep(1.52, 1.30, turn);
        let lip = smoothstep(0.034, 0.024, x) * smoothstep(0.0690, 0.0620, h);
        let bare = 1.0
            - 0.75
                * smoothstep(0.008, 0.002, (x - 0.017).abs())
                * smoothstep(0.026, 0.034, h)
                * smoothstep(0.042, 0.036, h);
        let mouth = smoothstep(0.0255, 0.0215, x)
            * smoothstep(0.0365, 0.0390, h)
            * smoothstep(0.0560, 0.0535, h);
        let area = grows * jaw.max(lip) * bare * (1.0 - mouth);
        if area <= 0.0 {
            return;
        }
        let area = area * (0.65 + 0.5 * brush.beard.at(q * 110.0));
        t.tone(area * 0.26, [0.72, 0.76, 0.80]);
        let [d, _] = brush.stubble.at(turn * 0.088 * 1500.0, h * 1500.0);
        let dot = smoothstep(0.34, 0.12, d);
        t.tone(area * dot * 0.42, self.hair);
        t.relief += 45e-6 * area * dot;
        t.roughness += 0.05 * area;
    }

    fn lips(&self, q: Vec3, front: f32, brush: &mut Brush, t: &mut Texel) {
        let (x, h) = (q.x * 1e3, q.y * 1e3);
        if x > 26.0 || !(34.0..60.0).contains(&h) {
            return;
        }
        let [edge, shine, wander, creases] = &mut brush.lips;
        let waver = 0.7 * (edge.at(q * 900.0) - 0.5);
        let top = LIP_LINE + (along(&LIP_TOP, x) - LIP_LINE) * (0.35 + 0.65 * self.lip) + waver;
        let bottom =
            LIP_LINE - (LIP_LINE - along(&LIP_BOTTOM, x)) * (0.35 + 0.65 * self.lip) + waver;
        let inside = (top - h).min(h - bottom).min(23.5 - x);
        // The border is soft below and marked by a fine light roll above.
        let on = front * smoothstep(-0.9, 0.9, inside);
        let red = [
            0.88 - 0.03 * self.fem,
            0.60 - 0.09 * self.fem,
            0.60 - 0.05 * self.fem,
        ];
        let pale = [1.0 - 0.25 * (1.0 - self.flush); 3];
        t.tone(on, red);
        t.tone(on, pale);
        t.tone(on * 0.35 * shine.at(q * 500.0), [0.86, 0.76, 0.78]);
        // Creases across the lips, fanning out from the middle.
        let fan = x * (1.0 - 0.012 * (h - LIP_LINE).abs()) + 0.4 * wander.at(q * 400.0);
        let crease = creases.at(Vec3::new(fan * 1.15, 3.0, h * 0.04));
        t.relief *= 1.0 - 0.8 * on;
        t.relief -= on * 110e-6 * smoothstep(0.50, 0.12, crease);
        t.roughness += on * (0.46 - t.roughness);
        let parting = (h - LIP_LINE).abs().max(x - 23.0);
        t.tone(
            front * 0.80 * smoothstep(1.3, 0.2, parting),
            [0.42, 0.26, 0.26],
        );
    }

    /// Rims, lash lines and the wet pink lining of the eyelids.
    fn lids(&self, q: Vec3, front: f32, t: &mut Texel) {
        let from = Vec2::new(
            q.x - self.eye.x - EYE_OPENING_AT[0],
            q.y - self.eye.y - EYE_OPENING_AT[1],
        );
        if from.length_squared() > 0.021_f32.powi(2) {
            return;
        }
        let from = Vec2::from_angle(-EYE_TILT).rotate(from);
        let [w, rise, drop] = self.opening.to_array();
        let arc = |height: f32, y: f32| {
            let radius = (w * w + height * height) / (2.0 * height);
            from.x.hypot(y - (height - radius)) - radius
        };
        let edge = arc(rise, from.y).max(arc(drop, -from.y));
        let upper = smoothstep(-0.0008, 0.0012, from.y);
        // Lining, and the paler wet rim on the edge of the lid.
        let lining = smoothstep(0.0001, -0.0006, edge);
        t.tone(front * lining, [1.0, 0.68, 0.64]);
        let rim = smoothstep(0.0013, 0.0004, edge) * (1.0 - lining);
        t.tone(front * rim * (1.0 - upper) * 0.8, [1.0, 0.74, 0.70]);
        t.roughness += front * (lining + rim * 0.7) * (0.30 - t.roughness);
        // Roots of the lashes darken the rim of the upper lid most.
        let outer = smoothstep(-0.0125, -0.0060, from.x);
        let roots = smoothstep(0.0030, 0.0014, edge) * smoothstep(-0.0002, 0.0006, edge);
        t.tone(
            front
                * roots
                * (upper * (0.62 + 0.25 * self.fem) * outer + (1.0 - upper) * 0.22 * outer),
            [0.20, 0.14, 0.13],
        );
        // The lid itself is thin, darker skin with fine creases.
        let lid = upper * smoothstep(0.0090, 0.0040, edge) * smoothstep(0.0, 0.0010, edge);
        t.tone(front * lid * 0.55, [0.86, 0.72, 0.72]);
        t.relief *= 1.0 - front * smoothstep(0.004, 0.0, edge);
        t.relief -= front * lid * 40e-6 * noise(Vec3::new(from.x * 350.0, edge * 2600.0, 1.0));
    }

    /// Shadow below the hairs of the brow, which are cards of their own.
    fn brow(&self, q: Vec3, front: f32, t: &mut Texel) {
        let Some((at, side)) = brow_at(q.x, q.y, self.fem) else {
            return;
        };
        let body = smoothstep(1.15, 0.30, side.abs())
            * smoothstep(-0.04, 0.10, at)
            * smoothstep(1.02, 0.80, at);
        let hairs = noise(Vec3::new((q.x - 0.5 * q.y) * 1700.0, q.y * 420.0, 0.0));
        t.tone(front * body * (0.16 + 0.22 * hairs), self.hair);
        for c in &mut t.tint {
            *c = c.min(BARE);
        }
    }
}

/// Center line of the brow over the eye: `(x, height, half width)` at `t` from its inner end.
pub(in crate::humanoid) fn brow_line(t: f32, fem: f32) -> [f32; 3] {
    let masc = 1.0 - fem;
    let arch = (0.0040 + 0.0022 * fem) * (t * 2.20).sin() - 0.0016 * t;
    [
        0.0115 + 0.0395 * t,
        0.1292 + 0.0014 * fem + arch,
        (0.0028 + 0.0009 * masc) * (1.0 - 0.66 * t * t) + 0.0004,
    ]
}

/// Where the head point `(x, h)` lies on the brow: along it, and across it in half widths.
fn brow_at(x: f32, h: f32, fem: f32) -> Option<(f32, f32)> {
    let at = (x - 0.0115) / 0.0395;
    if !(-0.05..=1.05).contains(&at) {
        return None;
    }
    let [_, center, half] = brow_line(at, fem);
    let side = (h - center) / half;
    (side.abs() < 1.2).then_some((at, side))
}

/// Piecewise smooth interpolation of a sorted table.
fn along(table: &[[f32; 2]; 6], x: f32) -> f32 {
    let hi = table
        .partition_point(|[a, _]| *a <= x)
        .clamp(1, table.len() - 1);
    let ([x0, y0], [x1, y1]) = (table[hi - 1], table[hi]);
    y0 + (y1 - y0) * ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(t: &Texel) -> [u32; 5] {
        let [r, g, b] = t.tint;
        [r, g, b, t.roughness, t.relief].map(f32::to_bits)
    }

    #[test]
    fn what_fades_out_early_has_no_effect_anyway() {
        for x in (0..4000).map(|i| i as f32 * 0.05) {
            assert_eq!(fade(x).to_bits(), (-x).exp().to_bits());
            let (mut direct, mut early) = (Texel::PLAIN, Texel::PLAIN);
            // The strongest tone of any mark, on skin of any brightness.
            for tint in [0.02, 0.37, 0.92, 1.0] {
                direct.tint = [tint; 3];
                early.tint = [tint; 3];
                direct.tone(1.4 * (-x).exp(), [0.0, 0.5, 0.99]);
                early.tone(1.4 * fade_tone(x), [0.0, 0.5, 0.99]);
                assert_eq!(bits(&direct), bits(&early), "at {x}");
            }
        }
    }

    #[test]
    fn a_used_brush_paints_like_a_new_one() {
        for seed in 0..6 {
            let p = HumanoidBodyParams::random(seed);
            let paint = Paint::new(&p, &Landmarks::new(&p));
            for row in 0..60 {
                let mut brush = Brush::new();
                for col in 0..300 {
                    let turn = std::f32::consts::PI * col as f32 / 299.0;
                    let (sin, cos) = turn.sin_cos();
                    let h = -0.03 + 0.27 * row as f32 / 59.0;
                    let q = Vec3::new(0.09 * sin, h, 0.09 * cos);
                    let (used, new) = (paint.head(q, &mut brush), paint.head(q, &mut Brush::new()));
                    assert_eq!(bits(&used), bits(&new), "at {q}");
                }
            }
        }
    }
}
