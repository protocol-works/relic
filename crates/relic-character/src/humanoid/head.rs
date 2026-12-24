//! Implicit surface of the head: skull, face, lids, ears and neck.
//!
//! The face is a smooth volume worked over with sculpting strokes, the way a clay head is built
//! up. Coordinates are those of [`Landmarks::face`]: `x` to the right, `h` above the chin and `z`
//! in front of the head axis, in meters of the reference head.

use std::f32::consts::TAU;

use glam::{EulerRot, Quat, Vec3};

use super::landmarks::Landmarks;
use super::params::HumanoidBodyParams;
use crate::sdf::{Loft, LoftSection, Relief, SdfField, SdfPrimitive, Stroke, StrokePoint};

/// Height, half breadth, front depth, back depth and exponent of the skull with its soft tissue,
/// up to its widest part. The [`CROWN`] continues it.
#[rustfmt::skip]
pub(super) const SKULL: [[f32; 5]; 13] = [
    [0.0045, 0.0215, 0.0715, 0.004, 2.0],
    [0.010, 0.0285, 0.0815, 0.006, 2.0],
    [0.017, 0.0350, 0.0868, 0.010, 2.0],
    [0.026, 0.0445, 0.0880, 0.018, 2.0],
    [0.038, 0.0535, 0.0876, 0.034, 2.0],
    [0.052, 0.0592, 0.0880, 0.052, 2.0],
    [0.068, 0.0628, 0.0885, 0.070, 2.0],
    [0.084, 0.0656, 0.0872, 0.084, 2.0],
    [0.102, 0.0668, 0.0860, 0.094, 2.05],
    [0.120, 0.0688, 0.0868, 0.099, 2.1],
    [0.138, 0.0712, 0.0905, 0.101, 2.2],
    [0.156, 0.0730, 0.0895, 0.099, 2.2],
    [0.174, 0.0730, 0.0868, 0.0965, 2.1],
];

/// The bare head and neck without any features, for hair to lie on.
pub(super) fn scalp(p: &HumanoidBodyParams, lm: &Landmarks) -> SdfField {
    let mut f = SdfField::new();
    sculpt_neck(&mut f, lm);
    f.add_union(skull(p, lm, 0.0), 0.021 * lm.hs);
    f
}

/// Rise of the rounded crown above the last row of [`SKULL`].
const CROWN: f32 = 0.0565;

/// Lofts the skull `grow` meters larger than it is.
fn skull(p: &HumanoidBodyParams, lm: &Landmarks, grow: f32) -> Loft {
    let hs = lm.hs;
    let (lo, hi) = (SKULL[0][0], SKULL[SKULL.len() - 1][0]);
    let sections = SKULL.map(|[h, side, front, back, e]| {
        // The jaw is the part of the outline that varies between people.
        let jaw = (1.0 - ((h - 0.036) / 0.050).powi(2)).max(0.0);
        let side = side * (1.0 + jaw * (0.18 * (p.jaw_width - 0.5) - 0.090 * lm.shape.fem))
            + jaw * 0.007 * lm.shape.fat.max(0.0);
        LoftSection::new(
            (h - lo) / (hi - lo),
            side * hs + grow,
            side * hs + grow,
            front * hs + grow,
            back * hs + grow,
        )
        .with_exponent(e)
    });
    Loft::new(
        lm.face(0.0, lo, 0.0),
        lm.face(0.0, hi, 0.0),
        Vec3::Z,
        &sections,
    )
    .with_caps(0.009 * hs + grow, CROWN * hs + grow)
}

pub(super) fn sculpt_head(f: &mut SdfField, p: &HumanoidBodyParams, lm: &Landmarks) {
    let hs = lm.hs;
    sculpt_neck(f, lm);
    let mut face = Strokes::new(lm);
    model_skull(&mut face, lm);
    model_eye_sockets(&mut face, lm);
    model_nose(&mut face, p, lm);
    model_mouth(&mut face, p, lm);
    f.add_union(Relief::new(skull(p, lm, 0.0), face.out), 0.021 * hs);
    carve_nostrils(f, p, lm);
    for x in [-1.0_f32, 1.0] {
        sculpt_ear(f, lm, x);
    }
    sculpt_lids(f, lm);
}

/// Collects strokes given in head coordinates as `[x, h, width, height]`, all in millimeters.
struct Strokes<'a> {
    lm: &'a Landmarks,
    out: Vec<Stroke>,
}

impl<'a> Strokes<'a> {
    fn new(lm: &'a Landmarks) -> Self {
        Self {
            lm,
            out: Vec::with_capacity(80),
        }
    }

    fn stroke(&self, x: f32, points: &[[f32; 4]]) -> Stroke {
        let mm = 1e-3;
        let points = points
            .iter()
            .map(|&[px, h, width, height]| {
                StrokePoint::new(
                    self.lm.face(x * px * mm, h * mm, 0.075),
                    width * mm * self.lm.hs,
                    height * mm * self.lm.hs,
                )
            })
            .collect();
        Stroke::new(points, Vec3::Z, 0.040 * self.lm.hs)
    }

    /// A stroke along or across the middle of the face.
    fn middle(&mut self, power: f32, points: &[[f32; 4]]) {
        self.out.push(self.stroke(1.0, points).with_power(power));
    }

    /// The same stroke on both halves of the face.
    fn pair(&mut self, power: f32, points: &[[f32; 4]]) {
        for x in [-1.0, 1.0] {
            self.out.push(self.stroke(x, points).with_power(power));
        }
    }
}

fn model_skull(s: &mut Strokes<'_>, lm: &Landmarks) {
    let (fem, fat, aged) = (lm.shape.fem, lm.shape.fat, lm.shape.aged);
    let masc = 1.0 - fem;
    let lean = (1.0 - 2.0 * fat).clamp(0.2, 1.5);
    // Glabella and brow ridge.
    s.middle(2.0, &[[0.0, 133.0, 11.0, 0.6 + 3.0 * masc]]);
    let ridge = 0.6 + 2.7 * masc;
    s.pair(
        2.0,
        &[
            [11.0, 132.0, 7.0, ridge * 0.7],
            [28.0, 133.5, 7.5, ridge],
            [44.0, 130.5, 8.0, ridge * 1.1],
            [53.0, 122.0, 8.0, ridge * 0.6],
        ],
    );
    // Forehead eminences, and the flat of the temples behind the end of the brow.
    s.pair(2.0, &[[24.0, 166.0, 18.0, 1.4 + 0.8 * fem]]);
    s.pair(2.0, &[[62.0, 140.0, 11.0, -2.6]]);
    // Cheekbone, running back towards the ear.
    let bone = 3.4 + 0.8 * fem;
    s.pair(
        2.0,
        &[
            [41.0, 95.0, 13.0, bone],
            [52.0, 98.0, 11.0, bone],
            [63.0, 101.0, 10.0, bone * 0.4],
        ],
    );
    // The soft cheek beside the nose sinks and hollows with age.
    s.pair(
        2.0,
        &[[
            32.0 + aged,
            80.0 - 6.0 * aged,
            14.0,
            2.8 + 2.2 * fem + 4.0 * fat.max(0.0),
        ]],
    );
    s.pair(
        2.0,
        &[[
            49.0,
            62.0,
            13.0,
            (-0.9 * lean * masc - 1.8 * aged).max(-6.0),
        ]],
    );
    // Fold from the wing of the nose around the mouth.
    let fold = -(0.5 + 1.7 * aged + 0.5 * masc);
    s.pair(
        2.0,
        &[
            [20.5, 76.0, 2.8, fold * 0.8],
            [26.0, 66.0, 3.4, fold],
            [31.0, 54.0, 4.0, fold * 0.7],
            [33.0, 44.0, 4.5, fold * 0.2],
        ],
    );
    // Chin: a mound with two corners in men, rounder and narrower in women.
    s.middle(2.0, &[[0.0, 17.0, 11.5, 3.8 - 0.8 * fem]]);
    s.pair(2.0, &[[11.0, 14.0, 7.5, 1.7 * masc]]);
    // Edge of the jaw, and the loose skin that breaks it with age.
    s.pair(
        2.0,
        &[
            [24.0, 14.0, 7.0, 1.0 + masc],
            [36.0, 24.0, 8.0, 1.4 + 1.4 * masc],
            [46.0, 36.0, 9.0, 1.2 + 1.2 * masc],
        ],
    );
    s.pair(2.0, &[[31.0, 22.0, 8.0, 3.2 * aged + 1.5 * fat.max(0.0)]]);
}

fn model_eye_sockets(s: &mut Strokes<'_>, lm: &Landmarks) {
    let (fem, aged) = (lm.shape.fem, lm.shape.aged);
    let masc = 1.0 - fem;
    // Broad hollow, deepest between the eye and the bridge of the nose.
    s.pair(
        2.6,
        &[
            [24.0, 117.5, 11.5, -6.8],
            [36.0, 116.5, 11.5, -5.6],
            [44.0, 115.5, 9.5, -2.8],
        ],
    );
    s.pair(2.0, &[[16.0, 121.0, 6.0, -4.2 - 0.8 * masc]]);
    // Skin that hangs from the brow over the outer half of the lid.
    s.pair(
        2.0,
        &[
            [22.0, 127.0, 4.2, 1.2 + 0.8 * masc],
            [35.0, 126.5, 4.8, 2.4 + 0.8 * aged + 0.9 * masc],
            [45.0, 121.5, 4.4, 1.9 + 1.0 * aged + 0.5 * masc],
        ],
    );
    // Bag below the eye, and the groove from the inner corner to the cheek.
    s.pair(
        2.0,
        &[
            [22.0, 105.5, 3.4, 0.5 + 0.8 * aged],
            [32.0, 103.5, 4.0, 0.7 + 1.3 * aged],
            [41.0, 106.0, 3.4, 0.4 + 0.6 * aged],
        ],
    );
    s.pair(
        2.0,
        &[
            [17.0, 108.0, 2.8, -0.9 - 0.6 * aged],
            [24.0, 100.0, 3.2, -1.0 - 1.0 * aged],
            [34.0, 96.5, 3.6, -0.5 - 0.8 * aged],
        ],
    );
}

/// How the nose departs from the average one.
fn nose_scale(p: &HumanoidBodyParams, lm: &Landmarks) -> (f32, f32) {
    let size = p.nose_size - 0.5 + 0.42 * (0.5 - lm.shape.fem) + 0.15 * lm.shape.aged;
    (size, 0.80 * (1.0 + 0.28 * size))
}

fn model_nose(s: &mut Strokes<'_>, p: &HumanoidBodyParams, lm: &Landmarks) {
    let (size, w) = nose_scale(p, lm);
    let masc = 1.0 - lm.shape.fem;
    let out = |height: f32| height * (1.0 + 0.36 * size);
    let low = 3.5 * size;
    // The bridge, flat-topped, from the root between the eyes to above the tip.
    s.middle(
        2.8,
        &[
            [0.0, 128.0, 8.5 * w, 1.0],
            [0.0, 119.0, 7.6 * w, out(5.6 + 0.6 * masc)],
            [0.0, 109.0, 8.2 * w, out(11.6 + 1.4 * masc)],
            [0.0, 98.0, 10.0 * w, out(17.6 + 0.8 * masc)],
            [0.0, 88.0 - low, 11.6 * w, out(20.6)],
            [0.0, 80.0 - low, 12.8 * w, out(18.0)],
            [0.0, 74.0 - low, 10.6 * w, out(8.5)],
        ],
    );
    // Ball of the tip.
    s.middle(2.4, &[[0.0, 82.5 - low, 8.4 * w, out(4.6)]]);
    s.middle(2.0, &[[0.0, 71.5 - low, 4.2 * w, 3.2]]);
    // Wings, and the groove that sets them off from the cheek and the tip.
    s.pair(
        2.6,
        &[
            [13.4 * w, 80.0 - low, 4.6 * w, 5.0],
            [15.2 * w, 75.5 - low, 5.2 * w, 7.0],
            [13.6 * w, 71.6 - low, 3.8 * w, 5.0],
        ],
    );
    s.pair(
        2.0,
        &[
            [21.4 * w, 71.0 - low, 2.0, -1.5],
            [22.4 * w, 77.5 - low, 2.1, -2.1],
            [17.4 * w, 85.0 - low, 2.6, -1.0],
            [11.5 * w, 86.0 - low, 3.0, -0.3],
        ],
    );
}

fn carve_nostrils(f: &mut SdfField, p: &HumanoidBodyParams, lm: &Landmarks) {
    let hs = lm.hs;
    let (size, w) = nose_scale(p, lm);
    let low = 0.0035 * size;
    for x in [-1.0_f32, 1.0] {
        f.add_subtract(
            SdfPrimitive::oriented_ellipsoid(
                lm.face(x * 0.0080 * w, 0.0700 - low, 0.0990 + 0.004 * size),
                Vec3::new(0.0036 * w, 0.0060, 0.0066 * w) * hs,
                Quat::from_euler(EulerRot::YXZ, -x * 0.42, -0.45, x * 0.12),
            ),
            0.0016 * hs,
        );
    }
}

/// Lip thickness relative to the average.
pub(super) fn lip_fullness(p: &HumanoidBodyParams, lm: &Landmarks) -> f32 {
    (0.74 + 0.52 * p.lip_fullness + 0.10 * lm.shape.fem - 0.28 * lm.shape.aged).max(0.45)
}

fn model_mouth(s: &mut Strokes<'_>, p: &HumanoidBodyParams, lm: &Landmarks) {
    let full = lip_fullness(p, lm);
    let aged = lm.shape.aged;
    // The teeth push the whole mouth forward.
    s.middle(2.4, &[[-11.3, 52.0, 16.0, 3.0], [11.3, 52.0, 16.0, 3.0]]);
    // Upper lip: a bow with a small tubercle in the middle.
    s.middle(
        2.2,
        &[
            [-22.6, 47.4, 1.6, 0.2],
            [-19.1, 48.8, 2.2, 1.0],
            [-12.2, 51.0, 3.0 * full, 2.4],
            [-5.0, 52.4, 3.3 * full, 3.2],
            [0.0, 51.2, 3.0 * full, 2.6],
            [5.0, 52.4, 3.3 * full, 3.2],
            [12.2, 51.0, 3.0 * full, 2.4],
            [19.1, 48.8, 2.2, 1.0],
            [22.6, 47.4, 1.6, 0.2],
        ],
    );
    s.middle(2.0, &[[0.0, 49.6, 3.0, 0.7]]);
    // Lower lip: two soft pads.
    s.middle(
        2.4,
        &[
            [-20.9, 46.4, 1.8, 0.2],
            [-13.9, 44.2, 3.2 * full, 2.2],
            [-6.0, 42.2, 4.4 * full, 3.7],
            [6.0, 42.2, 4.4 * full, 3.7],
            [13.9, 44.2, 3.2 * full, 2.2],
            [20.9, 46.4, 1.8, 0.2],
        ],
    );
    // Where the lips meet, ending in the dimples of the corners.
    s.middle(
        2.0,
        &[
            [-23.5, 46.8, 1.5, -1.6],
            [-12.2, 47.4, 1.25, -2.6],
            [0.0, 46.7, 1.25, -3.0],
            [12.2, 47.4, 1.25, -2.6],
            [23.5, 46.8, 1.5, -1.6],
        ],
    );
    s.pair(2.0, &[[24.8, 46.6, 3.4, -1.3 - 0.6 * aged]]);
    // Hollow above the chin, deepest in the middle.
    s.middle(
        2.0,
        &[
            [-13.1, 33.5, 4.5, -1.0],
            [0.0, 32.5, 5.2, -3.0],
            [13.1, 33.5, 4.5, -1.0],
        ],
    );
    // Philtrum between its two ridges.
    s.middle(2.0, &[[0.0, 65.0, 3.0, -0.8], [0.0, 56.8, 3.4, -1.1]]);
    s.pair(2.0, &[[4.6, 64.0, 2.6, 0.3], [5.6, 56.8, 2.6, 0.5]]);
}

fn sculpt_neck(f: &mut SdfField, lm: &Landmarks) {
    let s = lm.s;
    let (fem, muscle, fat) = (lm.shape.fem, lm.shape.muscle, lm.shape.fat);
    let k = (1.0 - 0.26 * fem + 0.16 * muscle + 0.22 * fat) * s;
    let base = lm.torso(0.0, 1.420, -0.030);
    let top = lm.face(0.0, 0.070, -0.026);
    f.add_union(
        Loft::new(
            base,
            top,
            Vec3::Z,
            &[
                LoftSection::ellipse(0.0, 0.059 * k, 0.056 * k),
                LoftSection::ellipse(0.35, 0.055 * k, 0.056 * k),
                LoftSection::ellipse(0.75, 0.050 * k, 0.052 * k),
                // Well inside the skull: side by side, the two would swell where they blend.
                LoftSection::new(1.0, 0.038 * k, 0.038 * k, 0.040 * k, 0.056 * k),
            ],
        )
        .with_caps(0.02 * s, 0.02 * s),
        0.030 * s,
    );
    for x in [-1.0_f32, 1.0] {
        // Sternomastoid, from behind the ear to the notch between the collarbones.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lm.face(x * 0.0500, 0.052, -0.032),
                lm.torso(x * 0.014, 1.440, 0.018),
                0.0095 * k,
                0.0070 * k,
            ),
            0.014 * s,
        );
    }
    // Thyroid cartilage.
    f.add_union(
        SdfPrimitive::ellipsoid(
            base.lerp(top, 0.60) + Vec3::new(0.0, 0.0, 0.050) * k,
            Vec3::new(0.010, 0.014, 0.0075 + 0.0045 * (1.0 - fem)) * s,
        ),
        0.014 * s,
    );
}

/// Half width of the opening between the lids, and its rise above and drop below the line
/// through its corners.
pub(super) fn eye_opening(lm: &Landmarks) -> Vec3 {
    let fem = lm.shape.fem;
    let heavy = 0.0005 * lm.shape.aged;
    Vec3::new(0.0128 + 0.0004 * fem, 0.0029 + 0.0006 * fem - heavy, 0.0043)
}
/// Middle of the opening relative to the eyeball, on the right side of the face.
pub(super) const EYE_OPENING_AT: [f32; 2] = [0.0004, -0.0004];
/// How much higher the outer corner of the eye is, as an angle.
pub(super) const EYE_TILT: f32 = 0.075;

fn sculpt_lids(f: &mut SdfField, lm: &Landmarks) {
    let hs = lm.hs;
    let r = lm.eye_radius / hs;
    let (fem, aged) = (lm.shape.fem, lm.shape.aged);
    for (eye, x) in lm.eyes.iter().zip([-1.0_f32, 1.0]) {
        let off = |dx: f32, dy: f32, dz: f32| *eye + Vec3::new(x * dx, dy, dz) * hs;
        // Closed lids over the eyeball.
        f.add_union(
            SdfPrimitive::ellipsoid(
                off(0.0006, 0.0, -0.0002),
                Vec3::new(r + 0.0056, r + 0.0020, r + 0.0024) * hs,
            ),
            0.0055 * hs,
        );
        // Crease of the upper lid, following the curve of the opening on the sculpted surface.
        const STEPS: usize = 9;
        let crease: Vec<(Vec3, f32)> = (0..=STEPS)
            .map(|i| {
                let t = i as f32 / STEPS as f32;
                let a = (0.16 + 0.60 * t) * 0.5 * TAU;
                let rise = 0.0034 + (0.0068 - 0.0010 * aged) * a.sin();
                let mut p = off(-0.0140 * a.cos(), rise, r + 0.012);
                for _ in 0..24 {
                    p.z -= f.eval_near_band(p, 0.03).0.max(-0.0005 * hs) * 0.8;
                }
                let radius = 0.0003 + (0.0006 + 0.0002 * fem) * (0.5 * TAU * t).sin();
                (p + Vec3::Z * (0.0003 * hs), radius * hs)
            })
            .collect();
        for pair in crease.windows(2) {
            let ((a, ra), (b, rb)) = (pair[0], pair[1]);
            f.add_subtract(SdfPrimitive::tapered_capsule(a, b, ra, rb), 0.0014 * hs);
        }
        let tilt = Quat::from_rotation_z(x * EYE_TILT);
        f.add_subtract(
            SdfPrimitive::Lens {
                center: off(EYE_OPENING_AT[0], EYE_OPENING_AT[1], r + 0.0040),
                half_width_rise_drop: eye_opening(lm) * hs,
                half_depth: 0.0125 * hs,
                rotation: tilt,
            },
            0.0010 * hs,
        );
        // Lining of the pocket: skin fills the corners, where the lids stand off the eyeball.
        f.add_union(
            SdfPrimitive::ellipsoid(
                off(0.0, 0.0, 0.0),
                Vec3::new(0.0155, r - 0.0006, 0.0094) * hs,
            ),
            0.0014 * hs,
        );
        // The caruncle in the corner beside the nose.
        f.add_union(
            SdfPrimitive::ellipsoid(
                off(-0.0116, -0.0012, r - 0.0052),
                Vec3::new(0.0019, 0.0016, 0.0022) * hs,
            ),
            0.0010 * hs,
        );
    }
}

/// The ear in its own plane: `x` forwards, `y` up, in millimeters from the middle of the ear.
fn sculpt_ear(f: &mut SdfField, lm: &Landmarks, x: f32) {
    let hs = lm.hs;
    // Leaning back, with the rear edge standing off the head.
    let turn = Quat::from_euler(EulerRot::YXZ, x * 0.40, -0.14, x * -0.14);
    let center = lm.face(x * 0.0688, 0.0960, -0.0080);
    // Outwards, up, forwards.
    let at = |forward: f32, up: f32, out: f32| {
        center + turn * (Vec3::new(x * out, up, forward) * (0.90e-3 * hs))
    };
    let tube = |f: &mut SdfField, path: &[[f32; 4]], blend: f32| {
        for pair in path.windows(2) {
            let ([fa, ua, oa, ra], [fb, ub, ob, rb]) = (pair[0], pair[1]);
            f.add_controlled_union(
                SdfPrimitive::tapered_capsule(
                    at(fa, ua, oa),
                    at(fb, ub, ob),
                    ra * 1e-3 * hs,
                    rb * 1e-3 * hs,
                ),
                blend * 1e-3 * hs,
                0.0,
            );
        }
    };
    // Thin plate behind everything.
    f.add_union(
        SdfPrimitive::oriented_ellipsoid(
            at(-2.8, 3.5, 0.6),
            Vec3::new(0.0040, 0.0305, 0.0185) * hs,
            turn,
        ),
        0.0040 * hs,
    );
    // Helix: the rolled rim from above the canal around the back to the lobe.
    #[rustfmt::skip]
    tube(f, &[
        [4.5, 1.0, 2.2, 1.4],
        [9.5, 8.0, 2.4, 1.9],
        [11.0, 17.0, 2.6, 2.1],
        [7.0, 26.5, 3.0, 2.2],
        [-2.5, 31.0, 3.4, 2.3],
        [-11.5, 27.5, 3.8, 2.3],
        [-17.0, 17.0, 4.2, 2.2],
        [-17.0, 4.0, 4.0, 2.0],
        [-13.0, -8.0, 3.4, 1.9],
        [-7.0, -17.0, 2.6, 2.0],
    ], 1.6);
    // Antihelix, with its upper branch.
    #[rustfmt::skip]
    tube(f, &[
        [2.0, 18.5, 2.6, 1.5],
        [-5.5, 14.0, 3.4, 2.0],
        [-9.5, 4.5, 3.9, 2.0],
        [-7.5, -6.0, 3.6, 2.0],
        [-1.0, -11.5, 3.2, 2.2],
    ], 2.2);
    #[rustfmt::skip]
    tube(f, &[[-5.5, 14.0, 3.2, 1.6], [-4.5, 23.0, 2.8, 1.3]], 2.2);
    // Lobe and tragus.
    f.add_union(
        SdfPrimitive::oriented_ellipsoid(
            at(0.5, -20.0, 1.8),
            Vec3::new(0.0032, 0.0072, 0.0066) * hs,
            turn,
        ),
        0.0034 * hs,
    );
    f.add_union(
        SdfPrimitive::oriented_ellipsoid(
            at(7.5, -4.5, 2.6),
            Vec3::new(0.0024, 0.0046, 0.0036) * hs,
            turn * Quat::from_rotation_y(x * 0.5),
        ),
        0.0030 * hs,
    );
    // Bowl that leads into the canal.
    f.add_subtract(
        SdfPrimitive::oriented_ellipsoid(
            at(0.0, -2.0, 5.2),
            Vec3::new(0.0044, 0.0085, 0.0066) * hs,
            turn,
        ),
        0.0018 * hs,
    );
    f.add_subtract(
        SdfPrimitive::oriented_ellipsoid(
            at(2.5, 9.5, 5.0),
            Vec3::new(0.0038, 0.0042, 0.0066) * hs,
            turn,
        ),
        0.0016 * hs,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_throat_recedes_below_the_chin_without_a_ledge() {
        let p = HumanoidBodyParams::default();
        let lm = Landmarks::new(&p);
        let mut field = SdfField::new();
        sculpt_head(&mut field, &p, &lm);
        for x in [0.0, 0.012, 0.022, 0.030] {
            // The skin met from the front, level by level downwards.
            let depth = |h: f32| {
                let mut z = 0.115;
                for _ in 0..400 {
                    let d = field.eval_near_band(lm.face(x, h, z), 0.03).0 / lm.hs;
                    if d < 5e-5 {
                        break;
                    }
                    z -= (0.4 * d).clamp(5e-5, 0.01);
                }
                z
            };
            let mut above = depth(0.010);
            for i in 1..15 {
                let h = 0.010 - 0.0015 * i as f32;
                let here = depth(h);
                assert!(
                    here < above + 0.0006,
                    "ledge at x {x}, h {h}: {above} -> {here}"
                );
                above = here;
            }
        }
    }
}
