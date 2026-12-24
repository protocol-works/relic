//! Grows locks out of the scalp and combs them into a style.
//!
//! Each lock follows a flow field step by step, held between the scalp and the thickness of the
//! style. All of it happens in head coordinates, in meters of a head of normal size.

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use relic_core::math::{hash, smoothstep};

use super::atlas::{OUTER, STRAY, TILES};
use super::{Lock, LockPoint};
use crate::humanoid::head::scalp;
use crate::humanoid::landmarks::Landmarks;
use crate::humanoid::params::{HairStyle, HumanoidBodyParams};
use crate::humanoid::skin::above_hairline;
use crate::sdf::SdfField;

/// Middle of the cranium that the roots are spread around.
const CRANIUM: Vec3 = Vec3::new(0.0, 0.135, -0.006);
/// Where a bun or a tail is tied.
const TIE: Vec3 = Vec3::new(0.0, 0.158, -0.104);
/// The parting of a bob, to one side of the middle.
const PARTING: f32 = 0.022;
/// How much the locks reach into the scalp.
const EMBED: f32 = 0.0015;

/// How a style is built.
struct Comb {
    style: HairStyle,
    /// Points spread over the whole sphere; the scalp gets about half of them.
    roots: usize,
    steps: usize,
    /// Width of a lock.
    width: f32,
}

/// Scalp with the ears, for collisions.
struct Scalp<'a> {
    lm: &'a Landmarks,
    skin: SdfField,
}

impl Scalp<'_> {
    /// Distance above the skin and the direction away from it.
    fn over(&self, q: Vec3) -> (f32, Vec3) {
        let (d, n) = self.skin.eval_near_band(self.lm.face(q.x, q.y, q.z), 0.3);
        (d / self.lm.hs, n.normalize_or(Vec3::Y))
    }

    /// The skin in direction `d` from the middle of the cranium.
    fn surface(&self, d: Vec3) -> Vec3 {
        let mut r = 0.16;
        for _ in 0..24 {
            r -= self.over(CRANIUM + d * r).0 * 0.9;
        }
        CRANIUM + d * r
    }
}

/// Every lock of the style of `p`.
pub(super) fn grow(p: &HumanoidBodyParams, lm: &Landmarks) -> Vec<Lock> {
    let scalp = Scalp {
        lm,
        skin: scalp(p, lm),
    };
    let comb = match p.hair {
        HairStyle::Bald | HairStyle::Buzz => return Vec::new(),
        HairStyle::Short => Comb {
            style: p.hair,
            roots: 7600,
            steps: 5,
            width: 0.0062,
        },
        HairStyle::Bob => Comb {
            style: p.hair,
            roots: 4200,
            steps: 12,
            width: 0.0105,
        },
        HairStyle::Bun | HairStyle::Ponytail => Comb {
            style: p.hair,
            roots: 3400,
            steps: 8,
            width: 0.0110,
        },
    };
    let mut locks = Vec::new();
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..comb.roots {
        let r = |k: i32| hash(i as i32, 700 + k);
        let y = 1.0 - 2.0 * (i as f32 + r(0)) / comb.roots as f32;
        let turn = golden * i as f32 + 0.5 * r(1);
        let ring = (1.0 - y * y).max(0.0).sqrt();
        let root = scalp.surface(Vec3::new(ring * turn.sin(), y, ring * turn.cos()));
        // An uneven hairline, thinner towards its edge.
        if above_hairline(root) < 0.012 * r(2) * r(2) - 0.001 {
            continue;
        }
        // Tucked behind the ear, a bob leaves only roots in front of it.
        if p.hair == HairStyle::Bob && root.x > 0.0 && root.y < 0.130 && root.z > -0.020 {
            continue;
        }
        locks.extend(comb.lock(&scalp, root, &r));
    }
    match p.hair {
        HairStyle::Ponytail => tail(&mut locks),
        HairStyle::Bun => bun(&mut locks),
        _ => {}
    }
    for lock in &mut locks {
        for point in &mut lock.points {
            point.position = lm.face(point.position.x, point.position.y, point.position.z);
            point.width *= lm.hs;
        }
    }
    locks
}

fn tile(index: usize) -> [f32; 2] {
    [
        index as f32 / TILES as f32,
        (index + 1) as f32 / TILES as f32,
    ]
}

impl Comb {
    /// Grows one lock from `root`; `r` gives the random numbers of this lock.
    fn lock(&self, scalp: &Scalp<'_>, root: Vec3, r: &impl Fn(i32) -> f32) -> Option<Lock> {
        let (_, up) = scalp.over(root);
        let layer = r(3);
        let stray = r(4) > 0.965;
        let (length, depth) = self.size(root);
        let length = length * (0.70 + 0.50 * r(5));
        let level = depth * layer * if stray { 1.5 } else { 1.0 };

        let mut q = root - up * EMBED;
        let flow = self.flow(q, up, root);
        let mut heading = (flow + up * self.lift(root)).normalize_or(up);
        let twist = Quat::from_axis_angle(heading, 0.34 * (r(6) - 0.5));
        let mut points = vec![LockPoint {
            position: q,
            normal: twist * (up - heading * up.dot(heading)).normalize_or(up),
            width: self.width * 0.7,
        }];
        for i in 1..=self.steps {
            let t = i as f32 / self.steps as f32;
            // Short steps at first: a long one would cut through the curve of the scalp.
            let before = (i - 1) as f32 / self.steps as f32;
            q += heading * (length * (t.powf(1.6) - before.powf(1.6)));
            let (over, out) = scalp.over(q);
            // The hair rises to its level near the root and closes in again at the tip.
            let floor = 0.0008 + level * smoothstep(0.0, 0.30, t);
            let ceiling = floor + 0.0030 + 0.05 * (1.0 - self.hold(q));
            if over < floor {
                q += out * (floor - over);
            } else if over > ceiling {
                q -= out * ((over - ceiling) * 0.7 * self.hold(q));
            }
            q = self.confine(q, root, layer);
            let last = points[points.len() - 1].position;
            let moved = (q - last).normalize_or(heading);
            let wander = Vec3::new(r(10 + i as i32) - 0.5, 0.0, r(40 + i as i32) - 0.5);
            let flow = self.flow(q, out, root);
            heading = (moved * 0.55 + flow * 0.60 + wander * 0.16).normalize_or(moved);
            let normal = (out - moved * out.dot(moved)).normalize_or(up);
            points.push(LockPoint {
                position: q,
                normal: Quat::from_axis_angle(moved, 0.34 * (r(6) - 0.5)) * normal,
                width: self.width * (1.0 - 0.35 * t),
            });
            if self.done(q, r(7)) {
                break;
            }
        }
        let index = if stray {
            STRAY
        } else if layer < 0.45 && above_hairline(root) > 0.020 {
            (r(8) * OUTER as f32) as usize
        } else {
            OUTER + (r(8) * (STRAY - OUTER) as f32) as usize
        };
        (points.len() > 2).then(|| Lock {
            points,
            tile: tile(index),
        })
    }

    /// Length of a lock and thickness of the hair at `root`.
    fn size(&self, root: Vec3) -> (f32, f32) {
        let top = smoothstep(0.125, 0.205, root.y);
        match self.style {
            HairStyle::Bald | HairStyle::Buzz => (0.0, 0.0),
            HairStyle::Short => {
                let nape = smoothstep(0.040, 0.095, root.y);
                (
                    0.014 + 0.018 * nape + 0.044 * top,
                    0.0025 + 0.0045 * nape + 0.0095 * top,
                )
            }
            HairStyle::Bob => (0.36, 0.006 + 0.009 * top),
            HairStyle::Bun | HairStyle::Ponytail => {
                (1.25 * root.distance(TIE) + 0.012, 0.0022 + 0.0028 * top)
            }
        }
    }

    /// How steeply the hair leaves the scalp at `root`.
    fn lift(&self, root: Vec3) -> f32 {
        match self.style {
            HairStyle::Short => {
                let front = smoothstep(0.040, 0.075, root.z) * smoothstep(0.165, 0.185, root.y);
                0.30 + 0.25 * smoothstep(0.150, 0.205, root.y) + 0.75 * front
            }
            HairStyle::Bob => 0.35 + 0.30 * smoothstep(0.012, 0.0, (root.x - PARTING).abs()),
            _ => 0.10,
        }
    }

    /// How firmly the head holds the hair at `q`: loose hair hangs freely.
    fn hold(&self, q: Vec3) -> f32 {
        match self.style {
            HairStyle::Bob => smoothstep(0.070, 0.130, q.y),
            _ => 1.0,
        }
    }

    /// Direction the hair is combed in at `q`, over a scalp that faces `out`.
    fn flow(&self, q: Vec3, out: Vec3, root: Vec3) -> Vec3 {
        let along = |d: Vec3| (d - out * d.dot(out)).normalize_or(d);
        match self.style {
            HairStyle::Bald | HairStyle::Buzz => out,
            HairStyle::Short => {
                // The hair above the forehead goes with the top, or it would fall into the face.
                let brow = smoothstep(0.040, 0.066, q.z) * smoothstep(0.158, 0.178, q.y);
                let top = smoothstep(0.172, 0.212, q.y).max(brow);
                let behind = smoothstep(-0.015, -0.065, q.z);
                let side = Vec3::new(0.0, -1.0, -0.35);
                // Forward from the crown, and swept across above the forehead.
                let front = smoothstep(0.030, 0.080, q.z);
                let over = Vec3::new(
                    0.40 + 0.75 * front,
                    0.10 + 0.55 * front,
                    0.95 - 0.70 * front,
                );
                let over = over.lerp(Vec3::new(0.10, -0.7, -0.7), behind);
                along(side.lerp(over, top))
            }
            HairStyle::Bob => {
                let side = if root.x > PARTING { 1.0 } else { -1.0 };
                let top = smoothstep(0.165, 0.215, q.y);
                let away = Vec3::new(side, -0.15, -0.30 - 2.5 * (root.z - 0.040).max(0.0));
                let back = smoothstep(-0.040, -0.085, root.z);
                let away = away.lerp(Vec3::new(side * 0.35, -0.6, -0.8), back);
                let fall = Vec3::new(0.0, -1.0, -0.10 * smoothstep(0.02, 0.06, q.z));
                let hold = self.hold(q);
                let flow = fall.lerp(away, top);
                flow.lerp(along(flow), hold).normalize_or(Vec3::NEG_Y)
            }
            HairStyle::Bun | HairStyle::Ponytail => along(TIE - q),
        }
    }

    /// Keeps the hair out of the face and around the ears.
    fn confine(&self, mut q: Vec3, root: Vec3, layer: f32) -> Vec3 {
        if self.style != HairStyle::Bob {
            return q;
        }
        let side = if root.x > PARTING { 1.0 } else { -1.0 };
        // One side is tucked behind the ear, the other hangs in front of it.
        let tucked = side > 0.0;
        let low = smoothstep(0.185, 0.125, q.y);
        let edge = if tucked { -0.022 } else { 0.030 };
        let front = 0.090 + (edge - 0.090) * low;
        if q.z > front {
            q.z += (front - q.z) * 0.75;
        }
        // Over the ear, and falling from there instead of closing in on the neck.
        let beside = smoothstep(-0.090, -0.040, q.z);
        let wide = if tucked { 0.066 } else { 0.080 } + 0.008 * layer;
        let ear = smoothstep(0.155, 0.110, q.y);
        let out = (wide - q.x * side).max(0.0) * ear * beside;
        q.x += side * out * 0.8;
        // Behind, it falls from the back of the head over the neck.
        let back = -0.086 - 0.010 * layer;
        let behind = smoothstep(0.050, 0.020, q.x.abs()) * ear * smoothstep(0.0, -0.05, q.z);
        if q.z > back {
            q.z += (back - q.z) * behind * 0.6;
        }
        q
    }

    /// Whether a lock ends at `q`.
    fn done(&self, q: Vec3, jitter: f32) -> bool {
        match self.style {
            HairStyle::Bob => q.y < 0.012 - 0.026 * jitter,
            HairStyle::Bun | HairStyle::Ponytail => q.distance(TIE) < 0.014,
            _ => false,
        }
    }
}

/// The hanging part of a ponytail.
fn tail(locks: &mut Vec<Lock>) {
    const PATH: [[f32; 3]; 7] = [
        // Height, depth, radius.
        [0.160, -0.100, 0.008],
        [0.166, -0.128, 0.013],
        [0.146, -0.152, 0.020],
        [0.102, -0.164, 0.023],
        [0.050, -0.162, 0.022],
        [0.000, -0.152, 0.016],
        [-0.040, -0.142, 0.008],
    ];
    for i in 0..420 {
        let r = |k: i32| hash(i, 900 + k);
        let around = TAU * r(0);
        let level = r(1).sqrt();
        let (sin, cos) = around.sin_cos();
        let last = PATH.len() - 1;
        let reach = 0.78 + 0.22 * r(2);
        let points = (0..=9)
            .map(|k| {
                let t = k as f32 / 9.0 * reach * last as f32;
                let (a, f) = (
                    (t as usize).min(last - 1),
                    t - (t as usize).min(last - 1) as f32,
                );
                let mix = |c: usize| PATH[a][c] * (1.0 - f) + PATH[a + 1][c] * f;
                let along = Vec3::new(
                    0.0,
                    PATH[a + 1][0] - PATH[a][0],
                    PATH[a + 1][1] - PATH[a][1],
                )
                .normalize_or(Vec3::NEG_Y);
                let out = Vec3::X.cross(along);
                let normal = Vec3::X * cos + out * sin;
                let sway = 0.004 * (t * 1.7 + 6.0 * r(3)).sin();
                LockPoint {
                    position: Vec3::new(sway, mix(0), mix(1)) + normal * (mix(2) * level),
                    normal,
                    width: 0.0115 * (1.0 - 0.3 * f32::from(k as u8) / 9.0),
                }
            })
            .collect();
        locks.push(Lock {
            points,
            tile: tile(pick(level, r(4), r(5))),
        });
    }
}

/// A knot: locks wound around a ball.
fn bun(locks: &mut Vec<Lock>) {
    let center = TIE + Vec3::new(0.0, 0.010, -0.020);
    let radii = Vec3::new(0.034, 0.033, 0.026);
    for i in 0..380 {
        let r = |k: i32| hash(i, 1100 + k);
        // Around the axis that points away from the head, with some disorder.
        let axis = Vec3::new(0.7 * (r(0) - 0.5), 0.35 + 0.7 * (r(1) - 0.5), -1.0).normalize();
        let level = 0.80 + 0.22 * r(2);
        let slant = 0.95 * (2.0 * r(3) - 1.0);
        let u = axis.any_orthonormal_vector();
        let w = axis.cross(u);
        let start = TAU * r(4);
        let points = (0..=8)
            .map(|k| {
                let a = start + 2.1 * k as f32 / 8.0;
                let ring = (1.0 - slant * slant).max(0.0).sqrt();
                let d = (u * a.cos() + w * a.sin()) * ring + axis * slant;
                LockPoint {
                    position: center + d * radii * level,
                    normal: (d / radii).normalize_or(d),
                    width: 0.0115,
                }
            })
            .collect();
        locks.push(Lock {
            points,
            tile: tile(pick((level - 0.80) / 0.22, r(5), r(6))),
        });
    }
}

/// Atlas tile for a lock at `level` between the inside and the outside.
fn pick(level: f32, random: f32, stray: f32) -> usize {
    if level < 0.6 {
        (random * OUTER as f32) as usize
    } else if stray > 0.96 {
        STRAY
    } else {
        OUTER + (random * (STRAY - OUTER) as f32) as usize
    }
}
