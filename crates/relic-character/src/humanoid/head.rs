//! Implicit surface of the head: skull, face, lids, ears and neck.
//!
//! Coordinates are those of [`Landmarks::face`]: `x` to the right, `h` above the chin and `z` in
//! front of the head axis, in meters of the reference head.

use glam::{EulerRot, Quat, Vec3};

use super::landmarks::Landmarks;
use super::params::HumanoidBodyParams;
use crate::sdf::{Loft, LoftSection, SdfField, SdfPrimitive};

/// Height, half breadth, front depth, back depth and exponent of the skull with its soft tissue.
#[rustfmt::skip]
pub(super) const SKULL: [[f32; 5]; 12] = [
    [0.016, 0.0400, 0.0800, 0.012, 2.2],
    [0.030, 0.0480, 0.0815, 0.022, 2.3],
    [0.046, 0.0545, 0.0825, 0.040, 2.3],
    [0.064, 0.0600, 0.0830, 0.062, 2.3],
    [0.084, 0.0645, 0.0830, 0.084, 2.3],
    [0.106, 0.0685, 0.0835, 0.096, 2.25],
    [0.130, 0.0725, 0.0880, 0.101, 2.2],
    [0.150, 0.0750, 0.0895, 0.100, 2.15],
    [0.170, 0.0750, 0.0850, 0.095, 2.1],
    [0.190, 0.0690, 0.0735, 0.083, 2.0],
    [0.206, 0.0580, 0.0590, 0.068, 2.0],
    [0.220, 0.0400, 0.0400, 0.047, 2.0],
];

/// Lofts the skull `grow` meters larger than it is.
pub(super) fn skull(p: &HumanoidBodyParams, lm: &Landmarks, grow: f32) -> Loft {
    let hs = lm.hs;
    let (lo, hi) = (SKULL[0][0], SKULL[SKULL.len() - 1][0]);
    let sections = SKULL.map(|[h, side, front, back, e]| {
        // The jaw is the part of the outline that varies between people.
        let jaw = (1.0 - ((h - 0.035) / 0.050).powi(2)).max(0.0);
        let side = side * (1.0 + jaw * (0.16 * (p.jaw_width - 0.5) - 0.07 * lm.shape.fem))
            + jaw * 0.006 * lm.shape.fat.max(0.0);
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
    .with_caps(0.014 * hs + grow, 0.012 * hs + grow)
}

pub(super) fn sculpt_head(f: &mut SdfField, p: &HumanoidBodyParams, lm: &Landmarks) {
    let hs = lm.hs;
    let (fem, fat, aged) = (lm.shape.fem, lm.shape.fat, lm.shape.aged);
    let masc = 1.0 - fem;
    let at = |x: f32, h: f32, z: f32| lm.face(x, h, z);
    let ball = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) * hs;

    sculpt_neck(f, lm);
    f.add_union(skull(p, lm, 0.0), 0.020 * hs);

    // Chin and the edge of the jaw.
    f.add_union(
        SdfPrimitive::ellipsoid(
            at(0.0, 0.0165, 0.0700),
            ball(0.0185 + 0.004 * masc, 0.0150, 0.0165),
        ),
        0.018 * hs,
    );
    for x in [-1.0_f32, 1.0] {
        let gonion = x * (0.0430 + 0.0045 * masc + 0.0080 * (p.jaw_width - 0.5));
        f.add_union(
            SdfPrimitive::tapered_capsule(
                at(gonion, 0.046 - 0.004 * masc, 0.008),
                at(x * 0.018, 0.0155, 0.0620),
                0.0105 * hs,
                0.0115 * hs,
            ),
            0.024 * hs,
        );
        // Cheekbone and the soft cheek below it, which sinks with age.
        f.add_union(
            SdfPrimitive::ellipsoid(at(x * 0.0480, 0.0950, 0.0440), ball(0.0150, 0.0110, 0.0200)),
            0.026 * hs,
        );
        f.add_union(
            SdfPrimitive::ellipsoid(
                at(x * 0.0330, 0.0680 - 0.008 * aged, 0.0520),
                ball(
                    0.0230 + 0.008 * fat,
                    0.0250,
                    0.0215 + 0.014 * fat + 0.002 * fem,
                ),
            ),
            0.024 * hs,
        );
        // Brow ridge.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                at(x * 0.0130, 0.1335, 0.0835 + 0.0015 * masc),
                at(x * 0.0440, 0.1360, 0.0640),
                (0.0062 + 0.0020 * masc) * hs,
                0.0068 * hs,
            ),
            0.013 * hs,
        );
    }

    // The muzzle carries the lips.
    f.add_union(
        SdfPrimitive::ellipsoid(at(0.0, 0.0500, 0.0600), ball(0.0310, 0.0215, 0.0275)),
        0.018 * hs,
    );
    sculpt_eyes(f, lm);
    sculpt_nose(f, p, lm);
    sculpt_mouth(f, p, lm);
    for x in [-1.0_f32, 1.0] {
        sculpt_ear(f, lm, x);
    }
}

fn sculpt_neck(f: &mut SdfField, lm: &Landmarks) {
    let s = lm.s;
    let (fem, muscle, fat) = (lm.shape.fem, lm.shape.muscle, lm.shape.fat);
    let k = (1.0 - 0.19 * fem + 0.16 * muscle + 0.22 * fat) * s;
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
                LoftSection::ellipse(0.75, 0.054 * k, 0.055 * k),
                LoftSection::ellipse(1.0, 0.053 * k, 0.054 * k),
            ],
        )
        .with_caps(0.02 * s, 0.02 * s),
        0.030 * s,
    );
    for x in [-1.0_f32, 1.0] {
        // Sternomastoid, from behind the ear to the notch between the collarbones.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lm.face(x * 0.0560, 0.058, -0.024),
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

/// Half extents of the opening between the lids.
pub(super) const EYE_OPENING: [f32; 2] = [0.0142, 0.0050];

fn sculpt_eyes(f: &mut SdfField, lm: &Landmarks) {
    let hs = lm.hs;
    let r = lm.eye_radius / hs;
    for (eye, x) in lm.eyes.iter().zip([-1.0_f32, 1.0]) {
        let off = |dx: f32, dy: f32, dz: f32| *eye + Vec3::new(x * dx, dy, dz) * hs;
        // Orbit, deepest beside the nose.
        f.add_subtract(
            SdfPrimitive::ellipsoid(
                off(-0.0020, 0.0010, 0.0245),
                Vec3::new(0.0210, 0.0130, 0.0110) * hs,
            ),
            0.012 * hs,
        );
        // Closed lids over the eyeball, then the almond between them. The pocket is only as deep
        // as the eyeball is round, so its corners are lined with skin.
        f.add_union(
            SdfPrimitive::ellipsoid(*eye, Vec3::new(r + 0.0050, r + 0.0030, r + 0.0030) * hs),
            0.0060 * hs,
        );
        let tilt = Quat::from_rotation_z(x * 0.06);
        f.add_subtract(
            SdfPrimitive::oriented_ellipsoid(
                off(0.0004, -0.0002, r + 0.0022),
                Vec3::new(EYE_OPENING[0], EYE_OPENING[1] + 0.0004, 0.0084) * hs,
                tilt,
            ),
            0.0012 * hs,
        );
        // The caruncle fills the corner beside the nose, where the lids stand off the eyeball.
        f.add_union(
            SdfPrimitive::ellipsoid(
                off(-0.0112, -0.0006, r - 0.0082),
                Vec3::new(0.0042, 0.0046, 0.0046) * hs,
            ),
            0.0015 * hs,
        );
        // Crease of the upper lid.
        f.add_subtract(
            SdfPrimitive::capsule(
                off(-0.0090, 0.0098, 0.0140),
                off(0.0115, 0.0094, 0.0105),
                0.0014 * hs,
            ),
            0.0036 * hs,
        );
    }
}

fn sculpt_nose(f: &mut SdfField, p: &HumanoidBodyParams, lm: &Landmarks) {
    let hs = lm.hs;
    let size = p.nose_size - 0.5 + 0.12 * (0.5 - lm.shape.fem) + 0.15 * lm.shape.aged;
    let at = |x: f32, h: f32, z: f32| lm.face(x, h, z);
    let w = 1.0 + 0.30 * size;
    // One wedge from the root between the eyes down to the tip.
    let ridge = |t: f32, half: f32, rise: f32| {
        LoftSection::new(
            t,
            half * w * hs,
            half * w * hs,
            (rise + 0.013 * size * t) * hs,
            0.016 * hs,
        )
    };
    f.add_union(
        Loft::new(
            at(0.0, 0.1260, 0.0730),
            at(0.0, 0.0775 - 0.005 * size, 0.0760),
            Vec3::Z,
            &[
                ridge(0.00, 0.0085, 0.0125),
                ridge(0.22, 0.0075, 0.0150),
                ridge(0.55, 0.0092, 0.0215),
                ridge(0.85, 0.0112, 0.0300),
                ridge(1.00, 0.0108, 0.0310),
            ],
        )
        .with_caps(0.006 * hs, 0.0070 * hs),
        0.010 * hs,
    );
    for x in [-1.0_f32, 1.0] {
        // Wing of the nose, then the nostril.
        f.add_union(
            SdfPrimitive::ellipsoid(
                at(x * 0.0115 * w, 0.0750 - 0.004 * size, 0.0885),
                Vec3::new(0.0062, 0.0072, 0.0110) * (w * hs),
            ),
            0.0070 * hs,
        );
        f.add_subtract(
            SdfPrimitive::oriented_ellipsoid(
                at(x * 0.0072 * w, 0.0685 - 0.005 * size, 0.0945 + 0.004 * size),
                Vec3::new(0.0034, 0.0036, 0.0060) * (w * hs),
                Quat::from_rotation_y(-x * 0.35),
            ),
            0.0025 * hs,
        );
    }
}

fn sculpt_mouth(f: &mut SdfField, p: &HumanoidBodyParams, lm: &Landmarks) {
    let hs = lm.hs;
    let full = (0.80 + 0.45 * p.lip_fullness + 0.08 * lm.shape.fem - 0.25 * lm.shape.aged).max(0.5);
    let at = |x: f32, h: f32, z: f32| lm.face(x, h, z);
    for x in [-1.0_f32, 1.0] {
        let corner = at(x * 0.0245, 0.0478, 0.0770);
        // Upper lip: a bow with its peak beside the middle.
        f.add_union(
            SdfPrimitive::tapered_capsule(
                at(x * 0.0045, 0.0512, 0.0876),
                corner,
                0.0040 * full * hs,
                0.0016 * hs,
            ),
            0.0035 * hs,
        );
        f.add_union(
            SdfPrimitive::tapered_capsule(
                at(0.0, 0.0434, 0.0866),
                at(x * 0.0205, 0.0466, 0.0790),
                0.0050 * full * hs,
                0.0018 * hs,
            ),
            0.0035 * hs,
        );
    }
    // The line where the lips meet, and the hollow above the chin.
    for x in [-1.0_f32, 1.0] {
        f.add_subtract(
            SdfPrimitive::tapered_capsule(
                at(0.0, 0.0474, 0.0945),
                at(x * 0.0235, 0.0476, 0.0815),
                0.0021 * hs,
                0.0014 * hs,
            ),
            0.0050 * hs,
        );
    }
    f.add_subtract(
        SdfPrimitive::capsule(
            at(-0.011, 0.0325, 0.0935),
            at(0.011, 0.0325, 0.0935),
            0.0050 * hs,
        ),
        0.0110 * hs,
    );
    // Philtrum.
    f.add_subtract(
        SdfPrimitive::capsule(
            at(0.0, 0.0570, 0.0940),
            at(0.0, 0.0660, 0.0955),
            0.0030 * hs,
        ),
        0.0055 * hs,
    );
}

fn sculpt_ear(f: &mut SdfField, lm: &Landmarks, x: f32) {
    let hs = lm.hs;
    // Leaning back, with the rear edge standing off the head.
    let turn = Quat::from_euler(EulerRot::YXZ, x * 0.42, -0.18, x * -0.10);
    let center = lm.face(x * 0.0765, 0.0985, -0.0060);
    let off = |v: Vec3| center + turn * (Vec3::new(x * v.x, v.y, v.z) * hs);
    f.add_union(
        SdfPrimitive::oriented_ellipsoid(center, Vec3::new(0.0062, 0.0310, 0.0175) * hs, turn),
        0.0050 * hs,
    );
    // Lobe, bowl and the fold inside the rim.
    f.add_union(
        SdfPrimitive::ellipsoid(
            off(Vec3::new(-0.0005, -0.0260, 0.0050)),
            Vec3::new(0.0040, 0.0075, 0.0068) * hs,
        ),
        0.0050 * hs,
    );
    f.add_subtract(
        SdfPrimitive::oriented_ellipsoid(
            off(Vec3::new(0.0078, -0.0050, 0.0045)),
            Vec3::new(0.0050, 0.0125, 0.0085) * hs,
            turn,
        ),
        0.0030 * hs,
    );
    f.add_subtract(
        SdfPrimitive::oriented_ellipsoid(
            off(Vec3::new(0.0080, 0.0150, -0.0010)),
            Vec3::new(0.0036, 0.0090, 0.0095) * hs,
            turn,
        ),
        0.0030 * hs,
    );
    // Tragus, in front of the ear canal.
    f.add_union(
        SdfPrimitive::ellipsoid(
            off(Vec3::new(0.0020, -0.0060, 0.0150)),
            Vec3::new(0.0035, 0.0060, 0.0040) * hs,
        ),
        0.0040 * hs,
    );
}
