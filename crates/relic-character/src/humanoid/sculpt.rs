//! Implicit body surface: torso, arms, hands, legs and feet.
//!
//! Every part is a loft through measured cross-sections of the reference body, plus the few
//! muscles and bones that break the outline.

use glam::{Quat, Vec3};
use relic_core::Aabb;

use super::head::sculpt_head;
use super::landmarks::{ArmJoints, Landmarks, LegJoints, side_sign};
use super::params::{Footwear, HumanoidBodyParams};
use crate::sdf::{DetailRegion, Loft, LoftSection, SdfField, SdfPrimitive};

/// Torso spacing the finer regions are proportional to.
pub(super) const DEFAULT_VOXEL: f32 = 0.0170;

/// Gradient control of limb blends: high, so that a bent or neighboring limb does not web.
const LIMB_CONTROL: f32 = 0.85;

pub(super) fn sculpt_body(p: &HumanoidBodyParams, lm: &Landmarks) -> SdfField {
    let mut f = SdfField::with_capacity(160);
    sculpt_torso(&mut f, lm);
    for (side, leg) in lm.legs.iter().enumerate() {
        sculpt_leg(&mut f, lm, side, leg);
        sculpt_foot(&mut f, lm, side, leg, p.outfit.footwear);
    }
    sculpt_head(&mut f, p, lm);
    for (side, arm) in lm.arms.iter().enumerate() {
        sculpt_arm(&mut f, lm, side, arm);
        sculpt_hand(&mut f, lm, arm);
    }
    f
}

/// Height of the cut between the finely sampled head and the rest of the body.
pub(super) fn neck_cut(lm: &Landmarks) -> Vec3 {
    lm.face(0.0, -0.034, -0.022)
}

/// The part of space that holds the head, reaching a little below [`neck_cut`].
pub(super) fn head_window(lm: &Landmarks) -> Aabb {
    let y = neck_cut(lm).y - 0.012 * lm.hs;
    let (lo, hi) = (lm.face(-0.15, 0.0, -0.16), lm.face(0.15, 0.26, 0.17));
    Aabb::new(Vec3::new(lo.x, y, lo.z), hi)
}

/// Spacing on the skull for a torso spacing of `voxel`, and the finer regions of the face.
pub(super) fn head_detail(lm: &Landmarks, voxel: f32) -> (f32, Vec<DetailRegion>) {
    let hs = lm.hs;
    let q = voxel / DEFAULT_VOXEL * hs;
    let region = |x: f32, h: f32, z: f32, half: [f32; 3], fine: f32| {
        DetailRegion::around(lm.face(x, h, z), Vec3::from_array(half) * hs, fine * q)
    };
    let mut out = vec![
        // The front of the face, then nose and mouth.
        region(0.0, 0.074, 0.080, [0.046, 0.066, 0.034], 0.0024),
        region(0.0, 0.0600, 0.098, [0.028, 0.028, 0.018], 0.0015),
        region(0.0, 0.0472, 0.092, [0.027, 0.0050, 0.010], 0.0010),
    ];
    for x in [-1.0, 1.0] {
        out.push(region(
            x * 0.0315,
            0.1175,
            0.074,
            [0.0160, 0.0085, 0.010],
            0.0009,
        ));
        out.push(region(
            x * 0.080,
            0.0985,
            -0.010,
            [0.012, 0.032, 0.020],
            0.0015,
        ));
    }
    (0.0056 * q, out)
}

/// Where the mesh is finer than on the torso, for a torso spacing of `voxel`.
pub(super) fn detail_regions(
    p: &HumanoidBodyParams,
    lm: &Landmarks,
    voxel: f32,
) -> Vec<DetailRegion> {
    let q = voxel / DEFAULT_VOXEL;
    let mut out = vec![DetailRegion::around(
        neck_cut(lm),
        Vec3::new(0.060, 0.012, 0.070) * lm.s,
        0.0084 * q * lm.hs,
    )];
    for arm in &lm.arms {
        let mut lo = arm.wrist;
        let mut hi = arm.wrist;
        for joint in arm.fingers.iter().flatten() {
            lo = lo.min(*joint);
            hi = hi.max(*joint);
        }
        let pad = Vec3::splat(0.008 * lm.hand_scale);
        out.push(DetailRegion::around(
            0.5 * (lo + hi),
            0.5 * (hi - lo) + pad,
            0.0049 * q * lm.hand_scale,
        ));
    }
    if p.outfit.footwear == Footwear::Barefoot {
        for leg in &lm.legs {
            out.push(DetailRegion::around(
                Vec3::new(leg.ball.x, 0.025 * lm.s, leg.ball.z + 0.030 * lm.s),
                Vec3::new(0.046, 0.026, 0.044) * lm.s,
                0.0063 * q * lm.s,
            ));
        }
    }
    out
}

/// Orders an `(outer, inner)` pair as the `+X` and `-X` half-widths of a limb on side `x`.
const fn lateral(x: f32, outer: f32, inner: f32) -> (f32, f32) {
    if x > 0.0 {
        (outer, inner)
    } else {
        (inner, outer)
    }
}

fn sculpt_torso(f: &mut SdfField, lm: &Landmarks) {
    let s = lm.s;
    let shape = lm.shape;
    let (fem, muscle, fat, aged) = (shape.fem, shape.muscle, shape.fat, shape.aged);

    // (reference height, axis z, half breadth, depth in front, depth behind, exponent)
    #[rustfmt::skip]
    const SECTIONS: [[f32; 6]; 14] = [
        [0.830, -0.006, 0.108, 0.060, 0.070, 2.1],
        [0.865, -0.006, 0.146, 0.082, 0.092, 2.2],
        [0.900, -0.005, 0.166, 0.094, 0.102, 2.3],
        [0.950, -0.004, 0.170, 0.101, 0.104, 2.4],
        [1.000,  0.000, 0.162, 0.103, 0.093, 2.4],
        [1.050,  0.002, 0.148, 0.102, 0.085, 2.4],
        [1.100,  0.002, 0.139, 0.101, 0.085, 2.4],
        [1.160,  0.002, 0.144, 0.104, 0.092, 2.4],
        [1.230,  0.000, 0.156, 0.110, 0.106, 2.4],
        [1.300, -0.004, 0.167, 0.111, 0.115, 2.4],
        [1.355, -0.010, 0.166, 0.099, 0.114, 2.4],
        [1.400, -0.018, 0.152, 0.080, 0.098, 2.3],
        [1.440, -0.026, 0.112, 0.060, 0.076, 2.1],
        [1.485, -0.030, 0.066, 0.050, 0.054, 2.0],
    ];
    const LO: f32 = SECTIONS[0][0];
    const HI: f32 = SECTIONS[SECTIONS.len() - 1][0];
    let bump = |y: f32, at: f32, width: f32| (-((y - at) / width).powi(2)).exp();
    let sections = SECTIONS.map(|[y, z, hx, front, back, e]| {
        let (hip, waist, chest) = (
            bump(y, 0.93, 0.075),
            bump(y, 1.09, 0.075),
            bump(y, 1.31, 0.10),
        );
        // Soft tissue settles on the belly and flanks of men and on the hips of women.
        let belly = bump(y, 1.04, 0.13);
        let side = hx
            + fem * (0.008 * hip - 0.020 * waist - 0.014 * chest)
            + fat * (0.050 * belly + 0.030 * hip * (0.6 + 0.8 * fem) + 0.022 * chest)
            + muscle * (0.026 * chest + 0.006 * waist)
            + aged * 0.008 * belly;
        let front = front + fat * (belly * (0.105 - 0.035 * fem) + 0.026 * chest + 0.020 * hip)
            - fem * (0.010 * waist + 0.012 * chest)
            + muscle * (0.012 * chest - 0.004 * belly)
            + aged * 0.018 * belly;
        let back = back
            + fat * (0.026 * belly + 0.030 * hip + 0.020 * chest)
            + fem * (0.004 * hip - 0.010 * chest)
            + muscle * 0.014 * chest;
        let z = z - 0.006 * aged * chest;
        LoftSection::new(
            (y - LO) / (HI - LO),
            side * s,
            side * s,
            front * s,
            back * s,
        )
        .with_center(0.0, z * s)
        .with_exponent(e)
    });
    f.add_union(
        Loft::new(
            lm.torso(0.0, LO, 0.0),
            lm.torso(0.0, HI, 0.0),
            Vec3::Z,
            &sections,
        )
        .with_caps(0.030 * s, 0.020 * s),
        0.03 * s,
    );

    let tone = (0.5 + muscle).clamp(0.0, 1.0);
    let lean = (1.0 - 1.4 * (fat + 0.10).max(0.0)).clamp(0.0, 1.0);
    for x in [-1.0_f32, 1.0] {
        // Trapezius: the slope from the neck to the shoulder.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lm.torso(x * 0.030, 1.480, -0.040),
                lm.torso(x * (0.140 - 0.012 * fem), 1.416, -0.030),
                (0.028 + 0.012 * muscle - 0.004 * fem) * s,
                (0.028 + 0.010 * muscle - 0.003 * fem) * s,
            ),
            0.045 * s,
        );
        // Collarbone.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lm.torso(x * 0.018, 1.436, 0.026),
                lm.torso(x * 0.130, 1.440, 0.006),
                0.0075 * s,
                0.0065 * s,
            ),
            0.016 * s,
        );
        // Breast tissue over the pectoral plate.
        if fem > 0.35 {
            let r = (0.043 + 0.026 * fat + 0.006 * fem) * s;
            f.add_union(
                SdfPrimitive::ellipsoid(
                    lm.torso(x * 0.070, 1.272 - 0.020 * aged, 0.076 + 0.020 * fat),
                    Vec3::new(1.10, 1.12, 0.92) * r,
                ),
                0.040 * s,
            );
        } else {
            f.add_union(
                SdfPrimitive::ellipsoid(
                    lm.torso(x * 0.074, 1.318, 0.066 + 0.010 * fat),
                    Vec3::new(0.076, 0.052, 0.030 + 0.020 * tone) * s,
                ),
                0.030 * s,
            );
        }
        // Latissimus, from the armpit to the waist.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lm.torso(x * (0.128 - 0.012 * fem), 1.330, -0.052),
                lm.torso(x * 0.088, 1.130, -0.040),
                (0.034 + 0.022 * muscle) * s,
                0.026 * s,
            ),
            0.045 * s,
        );
        // Shoulder blade.
        f.add_union(
            SdfPrimitive::ellipsoid(
                lm.torso(x * 0.078, 1.340, -0.106),
                Vec3::new(0.046, 0.066, 0.020) * s,
            ),
            0.035 * s,
        );
        // Buttock.
        let r = (0.074 + 0.030 * fat + 0.006 * fem + 0.010 * muscle) * s;
        f.add_union(
            SdfPrimitive::ellipsoid(
                lm.torso(x * 0.070, 0.905, -0.062),
                Vec3::new(1.0, 1.08, 0.86) * r,
            ),
            0.030 * s,
        );
    }
    // The furrow of the spine and, on lean bodies, the midline of the belly.
    f.add_subtract(
        SdfPrimitive::capsule(
            lm.torso(0.0, 1.02, -0.108 - 0.030 * fat),
            lm.torso(0.0, 1.36, -0.146 - 0.020 * fat),
            0.013 * s,
        ),
        0.030 * s,
    );
    if lean * tone > 0.15 {
        f.add_subtract(
            SdfPrimitive::capsule(
                lm.torso(0.0, 1.05, 0.116 + 0.10 * fat),
                lm.torso(0.0, 1.33, 0.122 + 0.03 * fat),
                0.009 * lean * tone * s,
            ),
            0.024 * s,
        );
    }
}

fn sculpt_arm(f: &mut SdfField, lm: &Landmarks, side: usize, arm: &ArmJoints) {
    let s = lm.s;
    let shape = lm.shape;
    let x = side_sign(side);
    let build = 1.0 - 0.13 * shape.fem + 0.28 * shape.fat;

    // (t, outer, inner, front, back, how much the section grows with muscle)
    #[rustfmt::skip]
    const UPPER: [[f32; 6]; 6] = [
        [0.00, 0.050, 0.042, 0.047, 0.050, 0.5],
        [0.20, 0.052, 0.041, 0.049, 0.049, 0.9],
        [0.42, 0.045, 0.041, 0.049, 0.048, 1.0],
        [0.62, 0.041, 0.040, 0.047, 0.045, 0.8],
        [0.82, 0.040, 0.038, 0.041, 0.041, 0.4],
        [1.00, 0.041, 0.040, 0.036, 0.038, 0.2],
    ];
    #[rustfmt::skip]
    const FORE: [[f32; 6]; 7] = [
        [0.00, 0.040, 0.040, 0.037, 0.039, 0.2],
        [0.15, 0.045, 0.040, 0.043, 0.041, 0.7],
        [0.30, 0.044, 0.038, 0.044, 0.040, 0.9],
        [0.55, 0.036, 0.032, 0.038, 0.035, 0.6],
        [0.80, 0.026, 0.023, 0.031, 0.029, 0.2],
        [0.94, 0.0205, 0.0195, 0.0290, 0.0265, 0.0],
        [1.00, 0.0195, 0.0185, 0.0285, 0.0260, 0.0],
    ];
    let limb = |rows: &[[f32; 6]], bone_like: f32| -> Vec<LoftSection> {
        rows.iter()
            .map(|&[t, outer, inner, front, back, grows]| {
                let k = (1.0 + (build - 1.0) * (1.0 - bone_like * t))
                    * (1.0 + 0.42 * shape.muscle * grows)
                    * s;
                let (plus, minus) = lateral(x, outer * k, inner * k);
                LoftSection::new(t, plus, minus, front * k, back * k)
            })
            .collect()
    };
    f.add_controlled_union(
        Loft::new(arm.shoulder, arm.elbow, Vec3::Z, &limb(&UPPER, 0.2))
            .with_caps(0.040 * s, 0.022 * s),
        0.034 * s,
        LIMB_CONTROL,
    );
    // Deltoid: caps the shoulder from the collarbone to a third of the upper arm.
    let r = (0.047 + 0.018 * shape.muscle - 0.006 * shape.fem + 0.010 * shape.fat) * s;
    f.add_controlled_union(
        SdfPrimitive::ellipsoid(
            arm.shoulder.lerp(arm.elbow, 0.13) + Vec3::new(x * 0.002, 0.0, 0.0) * s,
            Vec3::new(1.0, 1.10, 1.04) * r,
        ),
        0.030 * s,
        0.6,
    );
    // Acromion: the bony roof of the shoulder. It bridges the end of the collarbone and the
    // deltoid, which a slim arm would otherwise leave apart.
    f.add_union(
        SdfPrimitive::tapered_capsule(
            lm.torso(x * 0.090, 1.394, -0.012),
            arm.shoulder + Vec3::new(x * -0.006, 0.008, 0.0) * s,
            0.045 * s,
            0.95 * r,
        ),
        0.034 * s,
    );
    f.add_controlled_union(
        Loft::new(arm.elbow, arm.wrist, Vec3::Z, &limb(&FORE, 0.9)).with_caps(0.022 * s, 0.016 * s),
        0.008 * s,
        LIMB_CONTROL,
    );
    // Point of the elbow and the ulnar knob of the wrist.
    f.add_controlled_union(
        SdfPrimitive::ellipsoid(
            arm.elbow + Vec3::new(0.0, 0.004, -0.030) * s,
            Vec3::new(0.016, 0.022, 0.015) * s,
        ),
        0.018 * s,
        LIMB_CONTROL,
    );
    f.add_controlled_union(
        SdfPrimitive::ellipsoid(
            arm.twist.lerp(arm.wrist, 0.90) + Vec3::new(x * 0.012, 0.0, -0.016) * s,
            Vec3::splat(0.0085) * s,
        ),
        0.012 * s,
        LIMB_CONTROL,
    );
}

/// Radii of the finger joints and the tip, per finger.
const FINGER_RADII: [[f32; 4]; 5] = [
    [0.0140, 0.0112, 0.0102, 0.0088],
    [0.0088, 0.0083, 0.0076, 0.0066],
    [0.0090, 0.0085, 0.0078, 0.0068],
    [0.0087, 0.0081, 0.0074, 0.0064],
    [0.0078, 0.0072, 0.0066, 0.0058],
];

fn sculpt_hand(f: &mut SdfField, lm: &Landmarks, arm: &ArmJoints) {
    let k = lm.hand_scale * (1.0 - 0.05 * lm.shape.fem + 0.08 * lm.shape.fat);
    let frame = arm.hand;
    let at = |along: f32, thumbward: f32, palm: f32| {
        arm.wrist
            + (frame.along * along + frame.thumbward * thumbward + frame.palm * palm)
                * lm.hand_scale
    };
    // The loft measures `side` along +X, which is the back of a right hand but the palm of a left.
    let palm_is_plus_x = frame.palm.x > 0.0;
    #[rustfmt::skip]
    const PALM: [[f32; 6]; 6] = [
        // t, center thumbward, towards the thumb, towards the little finger, palm, back
        [0.00,  0.000, 0.0270, 0.0250, 0.0170, 0.0165],
        [0.20,  0.000, 0.0315, 0.0285, 0.0185, 0.0150],
        [0.45, -0.001, 0.0360, 0.0350, 0.0180, 0.0130],
        [0.75, -0.001, 0.0395, 0.0385, 0.0150, 0.0118],
        [0.95, -0.002, 0.0385, 0.0380, 0.0118, 0.0105],
        [1.00, -0.002, 0.0365, 0.0365, 0.0105, 0.0098],
    ];
    let sections = PALM.map(|[t, center, thumb, little, palm, back]| {
        let (plus, minus) = if palm_is_plus_x {
            (palm, back)
        } else {
            (back, palm)
        };
        LoftSection::new(t, plus * k, minus * k, thumb * k, little * k)
            .with_center(0.0, center * k)
            .with_exponent(2.5)
    });
    f.add_controlled_union(
        Loft::new(
            at(0.0, 0.0, 0.0),
            at(0.089, 0.0, 0.0),
            frame.thumbward,
            &sections,
        )
        .with_caps(0.014 * k, 0.010 * k),
        0.014 * k,
        LIMB_CONTROL,
    );
    // Ball of the thumb and the pad below the little finger.
    f.add_controlled_union(
        SdfPrimitive::tapered_capsule(
            at(0.018, 0.012, 0.008),
            arm.fingers[0][1] + frame.palm * (0.002 * k),
            0.0165 * k,
            0.0125 * k,
        ),
        0.012 * k,
        LIMB_CONTROL,
    );
    f.add_controlled_union(
        SdfPrimitive::tapered_capsule(
            at(0.022, -0.020, 0.007),
            at(0.068, -0.027, 0.006),
            0.0125 * k,
            0.0105 * k,
        ),
        0.012 * k,
        LIMB_CONTROL,
    );

    // Skin between the fingers, up to a third of the first phalanx.
    for pair in arm.fingers[1..].windows(2) {
        let web = |chain: &[Vec3; 4]| chain[0].lerp(chain[1], 0.24);
        f.add_controlled_union(
            SdfPrimitive::capsule(web(&pair[0]), web(&pair[1]), 0.0062 * k),
            0.004 * k,
            LIMB_CONTROL,
        );
    }
    for (finger, (chain, radii)) in arm.fingers.iter().zip(&FINGER_RADII).enumerate() {
        for joint in 0..3 {
            // Fingers barely blend, or neighbors would grow webs; phalanges blend into each other
            // because their radii already agree at the joint.
            let blend = if joint == 0 { 0.0045 } else { 0.0020 };
            f.add_controlled_union(
                SdfPrimitive::tapered_capsule(
                    chain[joint],
                    chain[joint + 1]
                        - (chain[joint + 1] - chain[joint]).normalize_or_zero()
                            * if joint == 2 { radii[3] * k } else { 0.0 },
                    radii[joint] * k,
                    radii[joint + 1] * k,
                ),
                blend * k,
                1.0,
            );
        }
        if finger > 0 {
            // Knuckle on the back of the hand.
            f.add_controlled_union(
                SdfPrimitive::ellipsoid(
                    chain[0] - frame.palm * (0.003 * k),
                    Vec3::splat(radii[0] * 0.98 * k),
                ),
                0.006 * k,
                LIMB_CONTROL,
            );
        }
    }
}

fn sculpt_leg(f: &mut SdfField, lm: &Landmarks, side: usize, leg: &LegJoints) {
    let s = lm.s;
    let shape = lm.shape;
    let x = side_sign(side);

    // (t, outer, inner, front, back, growth with muscle, growth with soft tissue)
    #[rustfmt::skip]
    const THIGH: [[f32; 7]; 8] = [
        [0.00, 0.082, 0.062, 0.082, 0.080, 0.4, 0.9],
        [0.14, 0.086, 0.074, 0.086, 0.086, 0.6, 1.0],
        [0.32, 0.080, 0.074, 0.086, 0.080, 0.8, 0.9],
        [0.55, 0.069, 0.067, 0.077, 0.069, 0.8, 0.7],
        [0.76, 0.058, 0.061, 0.064, 0.059, 0.6, 0.4],
        [0.90, 0.052, 0.055, 0.056, 0.052, 0.2, 0.3],
        [0.96, 0.051, 0.054, 0.056, 0.050, 0.1, 0.3],
        [1.00, 0.051, 0.053, 0.055, 0.050, 0.1, 0.3],
    ];
    #[rustfmt::skip]
    const SHIN: [[f32; 7]; 8] = [
        [0.00, 0.050, 0.051, 0.052, 0.050, 0.1, 0.3],
        [0.12, 0.052, 0.050, 0.045, 0.058, 0.4, 0.4],
        [0.27, 0.055, 0.052, 0.043, 0.067, 0.9, 0.5],
        [0.42, 0.050, 0.048, 0.041, 0.062, 0.9, 0.5],
        [0.65, 0.039, 0.037, 0.037, 0.046, 0.5, 0.3],
        [0.85, 0.032, 0.032, 0.034, 0.038, 0.1, 0.1],
        [0.95, 0.032, 0.033, 0.035, 0.040, 0.0, 0.1],
        [1.00, 0.033, 0.034, 0.038, 0.042, 0.0, 0.0],
    ];
    let limb = |rows: &[[f32; 7]], fem: f32| -> Vec<LoftSection> {
        rows.iter()
            .map(|&[t, outer, inner, front, back, muscle, fat]| {
                let k = (1.0
                    + 0.30 * shape.muscle * muscle
                    + 0.40 * shape.fat * fat
                    + fem * shape.fem * (0.5 - t))
                    * s;
                let (plus, minus) = lateral(x, outer * k, inner * k);
                LoftSection::new(t, plus, minus, front * k, back * k)
            })
            .collect()
    };
    f.add_controlled_union(
        Loft::new(leg.hip, leg.knee, Vec3::Z, &limb(&THIGH, 0.08)).with_caps(0.050 * s, 0.030 * s),
        0.030 * s,
        0.55,
    );
    f.add_controlled_union(
        Loft::new(leg.knee, leg.ankle, Vec3::Z, &limb(&SHIN, -0.02))
            .with_caps(0.030 * s, 0.024 * s),
        0.008 * s,
        LIMB_CONTROL,
    );
    // Kneecap, its tendon, and the ankle bones.
    f.add_controlled_union(
        SdfPrimitive::ellipsoid(
            leg.knee + Vec3::new(0.0, 0.010, 0.044) * s,
            Vec3::new(0.022, 0.026, 0.012) * s,
        ),
        0.026 * s,
        LIMB_CONTROL,
    );
    f.add_controlled_union(
        SdfPrimitive::capsule(
            leg.knee + Vec3::new(0.0, -0.018, 0.040) * s,
            leg.knee + Vec3::new(0.0, -0.056, 0.032) * s,
            0.008 * s,
        ),
        0.024 * s,
        LIMB_CONTROL,
    );
    for (out, up) in [(x, 0.000), (-x, 0.010)] {
        f.add_controlled_union(
            SdfPrimitive::ellipsoid(
                leg.ankle + Vec3::new(out * 0.029, up, 0.002) * s,
                Vec3::new(0.009, 0.013, 0.011) * s,
            ),
            0.014 * s,
            LIMB_CONTROL,
        );
    }
}

fn sculpt_foot(f: &mut SdfField, lm: &Landmarks, side: usize, leg: &LegJoints, footwear: Footwear) {
    let s = lm.s;
    let k = s * (1.0 - 0.05 * lm.shape.fem);
    let x = side_sign(side);
    // Feet point slightly outwards.
    let turn = Quat::from_rotation_y(x * 0.10);
    let origin = Vec3::new(leg.ankle.x, 0.0, leg.ankle.z);
    let at = |out: f32, y: f32, z: f32| origin + turn * Vec3::new(x * out * k, y * s, z * k);

    // (t, outer, inner, above, below)
    #[rustfmt::skip]
    const SOLE: [[f32; 5]; 7] = [
        [0.00, 0.0270, 0.0270, 0.050, 0.0190],
        [0.12, 0.0315, 0.0305, 0.056, 0.0215],
        [0.35, 0.0340, 0.0310, 0.058, 0.0205],
        [0.55, 0.0390, 0.0345, 0.046, 0.0195],
        [0.78, 0.0450, 0.0420, 0.022, 0.0205],
        [0.92, 0.0450, 0.0435, 0.009, 0.0205],
        [1.00, 0.0420, 0.0430, 0.003, 0.0190],
    ];
    let sections = SOLE.map(|[t, outer, inner, above, below]| {
        let (plus, minus) = lateral(x, outer * k, inner * k);
        LoftSection::new(t, plus, minus, above * s, below * s).with_exponent(2.6)
    });
    f.add_controlled_union(
        Loft::new(
            at(0.0, 0.022, -0.034),
            at(0.0, 0.022, 0.140),
            Vec3::Y,
            &sections,
        )
        .with_caps(0.024 * k, 0.012 * k),
        0.022 * s,
        LIMB_CONTROL,
    );
    // The instep, from the shin to the middle of the foot.
    f.add_controlled_union(
        SdfPrimitive::tapered_capsule(
            at(-0.002, 0.064, 0.006),
            at(-0.004, 0.036, 0.082),
            0.031 * k,
            0.022 * k,
        ),
        0.022 * s,
        LIMB_CONTROL,
    );
    if footwear != Footwear::Barefoot {
        return;
    }
    // (outward, reach of the tip, radius); the big toe is on the inside.
    const TOES: [[f32; 3]; 5] = [
        [-0.0275, 0.1870, 0.0135],
        [-0.0060, 0.1840, 0.0092],
        [0.0105, 0.1770, 0.0086],
        [0.0250, 0.1675, 0.0082],
        [0.0375, 0.1560, 0.0078],
    ];
    for [out, reach, r] in TOES {
        let bend = at(out, r / s * k + 0.0065, reach - 0.026);
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(at(out * 0.94, 0.018, reach - 0.062), bend, r * k, r * k),
            0.012 * k,
            LIMB_CONTROL,
        );
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(
                bend,
                at(out, r / s * k + 0.0005, reach - r),
                r * k,
                r * 1.02 * k,
            ),
            0.003 * k,
            1.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skipping blocks far from the surface must not change where the surface is.
    #[test]
    fn block_culling_matches_sampling_every_node() {
        for seed in 0..6 {
            let p = HumanoidBodyParams::random(seed);
            let lm = Landmarks::new(&p);
            let field = sculpt_body(&p, &lm);
            let voxel = 0.020;
            let culled = field.evaluate_graded_grid(voxel, &detail_regions(&p, &lm, voxel));
            let band = culled.voxel_size * 1.65;

            let mut full = culled.clone();
            let [nx, ny, nz] = full.dims;
            for iz in 1..nz - 1 {
                for iy in 1..ny - 1 {
                    for ix in 1..nx - 1 {
                        let at = full.voxel_pos(ix, iy, iz);
                        let i = full.linear_index(ix, iy, iz);
                        full.values[i] = field.eval_near_band(at, band).0.min(band);
                    }
                }
            }
            full.resolve_checkerboard_saddles();
            for (i, (a, b)) in culled.values.iter().zip(&full.values).enumerate() {
                assert_eq!(*a <= 0.0, *b <= 0.0, "seed {seed}, node {i}: {a} or {b}");
                if b.abs() < 0.3 * band {
                    assert!((a - b).abs() < 1e-5, "seed {seed}, node {i}: {a} or {b}");
                }
            }
        }
    }
}
