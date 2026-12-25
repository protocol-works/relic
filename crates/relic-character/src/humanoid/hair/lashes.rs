//! The hairs of the brows and the eyelashes.

use glam::{Vec2, Vec3};
use relic_core::math::{hash, smoothstep};

use super::{Lock, LockPoint, grow_each, repeat};
use crate::humanoid::head::{EYE_OPENING_AT, EYE_TILT, eye_opening};
use crate::humanoid::landmarks::Landmarks;
use crate::humanoid::skin::brow_line;
use crate::sdf::SdfField;

const BROW: [f32; 2] = [0.0, 0.5];
const LASH: [f32; 2] = [0.5, 1.0];

/// Every lock of both brows and all four lids.
pub(super) fn grow(lm: &Landmarks, field: &SdfField) -> Vec<Lock> {
    let mut locks = Vec::new();
    for (eye, side) in lm.eyes.iter().zip([-1.0_f32, 1.0]) {
        locks.extend(brow(lm, field, side));
        locks.extend(lids(lm, field, lm.to_face(*eye), side));
    }
    locks
}

/// The skin straight behind the head point `(x, h)`, and its normal.
fn skin(lm: &Landmarks, field: &SdfField, x: f32, h: f32) -> (Vec3, Vec3) {
    let mut q = lm.face(x, h, 0.115);
    q.z = repeat(40, q.z, |z| {
        z - field
            .eval_near_band(q.with_z(z), 0.03)
            .0
            .max(-0.0005 * lm.hs)
            * 0.8
    });
    (lm.to_face(q), field.normal_at(q, 0.0010 * lm.hs))
}

fn place(lm: &Landmarks, q: Vec3) -> Vec3 {
    lm.face(q.x, q.y, q.z)
}

fn brow(lm: &Landmarks, field: &SdfField, side: f32) -> Vec<Lock> {
    let fem = lm.shape.fem;
    let count = (110.0 - 34.0 * fem) as usize;
    grow_each(count, |i| {
        let r = |k: i32| hash(i as i32, 1300 + k);
        let t = (i as f32 + r(0)) / count as f32;
        let [x, h, half] = brow_line(t, fem);
        let across = 2.0 * r(1) - 1.0;
        // The hairs stand up at the inner end, lie sideways further out, and the upper ones
        // point down to meet the lower ones.
        let rise = 0.95 - 1.4 * smoothstep(0.0, 0.40, t) - 0.45 * across * smoothstep(0.1, 0.5, t);
        let sideways = 0.35 + 0.9 * smoothstep(0.0, 0.30, t);
        let length =
            (0.0068 + 0.0030 * smoothstep(0.0, 0.5, t) - 0.0035 * t * t) * (0.75 + 0.5 * r(2));
        let root = Vec2::new(
            x,
            h + across * half * (0.55 + 0.25 * smoothstep(0.0, 0.18, t)),
        );
        let heading = Vec2::new(sideways, rise).normalize_or(Vec2::X);
        let heading = Vec2::from_angle(0.5 * (r(3) - 0.5)).rotate(heading);
        let points = (0..=3)
            .map(|k| {
                let s = k as f32 / 3.0;
                let at = root + heading * (length * (s - 0.3));
                let (q, n) = skin(lm, field, side * at.x, at.y);
                LockPoint {
                    position: place(lm, q + n * (-0.0002 + 0.0010 * s)),
                    normal: n,
                    width: 0.0018 * lm.hs,
                }
            })
            .collect();
        Some(Lock { points, tile: BROW })
    })
}

fn lids(lm: &Landmarks, field: &SdfField, eye: Vec3, side: f32) -> Vec<Lock> {
    let fem = lm.shape.fem;
    let opening = eye_opening(lm);
    const UPPER: usize = 26;
    const LOWER: usize = 14;
    grow_each(UPPER + LOWER, |i| {
        let upper = i < UPPER;
        let (i, count) = if upper {
            (i, UPPER)
        } else {
            (i - UPPER, LOWER)
        };
        let (height, sign) = if upper {
            (opening.y, 1.0)
        } else {
            (opening.z, -1.0)
        };
        let w = opening.x;
        let radius = (w * w + height * height) / (2.0 * height);
        let r = |k: i32| hash(i as i32 + if upper { 0 } else { 50 }, 1500 + k);
        // From the inner to the outer corner.
        let s = -0.80 + 1.74 * (i as f32 + r(0)) / count as f32;
        let x = s * w;
        let y = (radius * radius - x * x).max(0.0).sqrt() - (radius - height);
        // Just outside the edge of the opening.
        let edge = Vec2::from_angle(EYE_TILT).rotate(Vec2::new(x, sign * (y + 0.0007)));
        let at = edge + Vec2::from_array(EYE_OPENING_AT) + Vec2::new(eye.x.abs(), eye.y);
        let (root, _) = skin(lm, field, side * at.x, at.y);
        let grown = 0.45 + 0.55 * smoothstep(-0.9, 0.35, s);
        let length = if upper { 0.0078 + 0.0022 * fem } else { 0.0046 } * grown;
        let length = length * (0.80 + 0.35 * r(1));
        let fan = 0.55 * s + 0.25 * (r(2) - 0.5);
        let mut heading = Vec3::new(side * fan, -0.12 * sign, 1.0).normalize();
        let mut q = root - heading * 0.0004;
        let mut points = Vec::with_capacity(5);
        for k in 0..=4 {
            let up = Vec3::new(0.0, sign, 0.0);
            points.push(LockPoint {
                position: place(lm, q),
                normal: (up - heading * up.dot(heading)).normalize_or(up),
                width: 0.0034 * lm.hs * (1.0 + 0.10 * k as f32),
            });
            q += heading * (length / 4.0);
            heading = (heading + up * 0.27).normalize();
        }
        Some(Lock { points, tile: LASH })
    })
}
