//! Clothes: tops and bottoms cut from the body surface, and sneakers built around the foot.

use glam::{Quat, Vec3};
use relic_core::color::mix_rgb;
use relic_core::math::smoothstep;
use relic_core::{MeshData, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial};

use super::cloth::Cloth;
use super::fabric::{Fabric, TILE, TRIM};
use super::landmarks::{ArmJoints, Landmarks, side_sign};
use super::params::{BottomStyle, Footwear, HumanoidBodyParams, TopStyle};
use super::rig::{B_ARM, B_LEG};
use super::sheet::{Sheet, SheetPoint, Slabs};
use crate::character::{SurfaceMaps, hex_to_linear};
use crate::parallel::join;
use crate::sdf::{Loft, LoftSection, SdfField, SdfPrimitive};
use crate::skin_weights::{SkinBinding, strongest_four};
use crate::surface_nets::{SurfaceNetsConfig, extract_surface_nets};

/// How far the body is pulled in below cloth, so that it never pokes through.
const TUCK: f32 = 0.006;
/// Height of the sole of a shoe above the ground.
const SOLE_HEIGHT: f32 = 0.024;

/// Builds the clothes of `p` and tucks the body in below them.
pub(super) fn dress(
    p: &HumanoidBodyParams,
    lm: &Landmarks,
    body: &mut MeshData,
    binding: &SkinBinding,
    skeleton: &Skeleton,
) -> Vec<(SkinnedMesh, SurfaceMaps)> {
    let s = lm.s;
    let arm_share: Vec<[f32; 2]> = binding
        .joints
        .iter()
        .zip(&binding.weights)
        .map(|(joints, weights)| arm_weights(joints, weights))
        .collect();
    let top = |q: Vec3, i: usize| top_coverage(p.outfit.top, lm, q, arm_share[i]);
    let bottom = |q: Vec3, i: usize| {
        if arm_share[i][0] + arm_share[i][1] > 0.5 {
            return -1.0;
        }
        bottom_coverage(p.outfit.bottom, lm, q)
    };

    let cut_from: &MeshData = body;
    let make_bottom = || {
        let mut sheet = Sheet::cut(cut_from, binding, bottom)?;
        let clearance = |y: f32| {
            let waist = lm.torso_y(1.00);
            let fall = smoothstep(waist, waist - 0.30 * s, y);
            match p.outfit.bottom {
                BottomStyle::Shorts => (0.004 + 0.012 * fall) * s,
                BottomStyle::Trousers => {
                    // Straight legs: loose over the shin, close at the knee.
                    let shin = smoothstep(lm.legs[0].knee.y, lm.legs[0].ankle.y, y);
                    (0.004 + 0.006 * fall + 0.012 * shin) * s
                }
            }
        };
        sheet.lift(|q| clearance(q.skin.y));
        sheet.drape(6, |q| 0.7 * clearance(q.skin.y));
        let waist = lm.torso_y(1.00);
        let (hip, knee, ankle) = (lm.legs[0].hip.y, lm.legs[0].knee.y, lm.legs[0].ankle.y);
        sheet.settle(&Cloth {
            clearance: |q: &SheetPoint| 0.35 * clearance(q.skin.y),
            ease: |q: &SheetPoint| {
                let y = q.skin.y;
                let bend = 1.0 - ((y - knee) / (0.13 * s)).abs().min(1.0);
                let stack = smoothstep(ankle + 0.16 * s, ankle + 0.02 * s, y);
                let loose = smoothstep(waist, hip - 0.08 * s, y);
                [0.006 * loose + 0.040 * bend + 0.095 * stack, 0.030 * loose]
            },
            hold: |q: &SheetPoint| {
                let hem = smoothstep(0.012 * s, 0.0, q.skin.y - ankle - 0.004 * s);
                smoothstep(waist - 0.02 * s, waist, q.skin.y).max(hem)
            },
            stiffness: 0.10,
        });
        sheet.refine();
        sheet.drape(3, |q| 0.35 * clearance(q.skin.y));
        sheet.crease(TRIM * s);
        sheet.close_rim(0.0025 * s);
        let slabs = Slabs::new(&sheet);
        for path in trouser_seams(lm) {
            sheet.stitch(&slabs, &path, SEAM * s, TILE * s, SEAM_BAND);
        }
        let material = |rough| fabric(p.outfit.bottom_hex, rough, 0.30);
        let crotch = lm.legs[0].hip.y - 0.075 * s;
        let meshes = sheet.into_skinned(
            vec![
                ("humanoid_bottom", material(0.84)),
                ("humanoid_bottom_hem", material(0.84)),
            ],
            skeleton,
            |q, inset| {
                let chart = if q.y > crotch {
                    2
                } else {
                    usize::from(q.x > 0.0)
                };
                (usize::from(inset < TRIM * s), chart)
            },
            |part, chart, q| {
                let at = q.skin;
                let along = if chart == 2 {
                    at.x.abs().atan2(at.z) * 0.150
                } else {
                    let leg = &lm.legs[chart];
                    (at.x.abs() - leg.hip.x.abs()).atan2(at.z + 0.008 * s).abs() * 0.070
                };
                panel_uv(part, along, at.y / s, q.inset / s, false)
            },
        );
        let maps = [Fabric::Denim.panel(), Fabric::Denim.trim()];
        Some(meshes.into_iter().zip(maps).collect::<Vec<_>>())
    };
    let make_top = || {
        let mut sheet = Sheet::cut(cut_from, binding, top)?;
        let clearance = |q: Vec3| {
            // Rests on the shoulders and hangs free below, always over the waistband.
            let hang = smoothstep(lm.torso_y(1.36), lm.torso_y(1.06), q.y);
            match p.outfit.top {
                TopStyle::Tank => (0.0035 + 0.0085 * hang) * s,
                TopStyle::Tee | TopStyle::LongSleeve => (0.0045 + 0.0095 * hang) * s,
            }
        };
        let sleeve = |q: Vec3| match p.outfit.top {
            TopStyle::Tee => {
                let side = usize::from(q.x > 0.0);
                0.007 * s * smoothstep(0.15, 0.50, along_arm(&lm.arms[side], q))
            }
            _ => 0.0,
        };
        let on_arm = |q: Vec3| {
            let side = usize::from(q.x > 0.0);
            q.x.abs() > lm.arms[side].shoulder.x.abs() * 1.12
        };
        let clearance = |q: Vec3| {
            if on_arm(q) {
                0.0055 * s + sleeve(q)
            } else {
                clearance(q)
            }
        };
        sheet.lift(|q| clearance(q.skin));
        sheet.drape(8, |q| 0.75 * clearance(q.skin));
        sheet.settle(&Cloth {
            clearance: |q: &SheetPoint| 0.40 * clearance(q.skin),
            ease: |q: &SheetPoint| {
                let hang = smoothstep(lm.torso_y(1.40), lm.torso_y(1.10), q.skin.y);
                if on_arm(q.skin) {
                    [0.050, 0.070]
                } else {
                    [0.015 + 0.035 * hang, 0.030 + 0.075 * hang]
                }
            },
            // The collar lies flat around the neck.
            hold: |q: &SheetPoint| {
                smoothstep(0.030 * s, 0.010 * s, q.inset)
                    * smoothstep(1.38, 1.42, lm.ref_torso_y(q.skin.y))
            },
            stiffness: 0.07,
        });
        sheet.refine();
        sheet.drape(3, |q| 0.40 * clearance(q.skin));
        for q in &mut sheet.points {
            // Draping slid the cloth over the skin, which would leave the seam of the collar wavy.
            if q.inset > 0.004 * s && q.skin.y > lm.torso_y(1.395) && !on_arm(q.skin) {
                q.inset = top_coverage(p.outfit.top, lm, q.pos, [0.0; 2]).max(0.004 * s);
            }
        }
        sheet.crease(TRIM * s);
        sheet.close_rim(0.0025 * s);
        if p.outfit.top != TopStyle::Tank {
            let slabs = Slabs::new(&sheet);
            for arm in &lm.arms {
                sheet.stitch(&slabs, &armhole(lm, arm), SEAM * s, TILE * s, SEAM_BAND);
            }
        }
        let material = |rough| fabric(p.outfit.top_hex, rough, 0.40);
        let collar = lm.torso_y(1.395);
        let meshes = sheet.into_skinned(
            vec![
                ("humanoid_top", material(0.88)),
                ("humanoid_top_hem", material(0.88)),
            ],
            skeleton,
            |q, inset| {
                let trim = usize::from(inset < TRIM * s);
                if on_arm(q) {
                    (trim, usize::from(q.x > 0.0))
                } else if trim == 1 && q.y > collar {
                    (1, 3)
                } else {
                    (trim, 2)
                }
            },
            |part, chart, q| {
                let at = q.skin;
                let (along, up) = match chart {
                    2 => (at.x.abs().atan2(at.z + 0.010 * s) * 0.150, at.y / s),
                    3 => (at.x.abs().atan2(at.z + 0.030 * s) * 0.075, at.y / s),
                    side => {
                        let arm = &lm.arms[side];
                        let axis = (arm.elbow - arm.shoulder).normalize_or(Vec3::NEG_Y);
                        let out = Vec3::Z.cross(axis).normalize_or(Vec3::Y);
                        let rel = at - arm.shoulder;
                        let turn = rel.dot(out).atan2(rel.dot(Vec3::Z)).abs();
                        (turn * 0.055, -rel.dot(axis) / s)
                    }
                };
                panel_uv(part, along, up, q.inset / s, chart == 3)
            },
        );
        let maps = [Fabric::Jersey.panel(), Fabric::Jersey.trim()];
        Some(meshes.into_iter().zip(maps).collect::<Vec<_>>())
    };
    let shod = p.outfit.footwear == Footwear::Sneakers;
    let make_shoes = || {
        if shod {
            sneakers(p, lm, skeleton)
        } else {
            Vec::new()
        }
    };
    let (bottoms, (shoes, tops)) = join(make_bottom, || join(make_shoes, make_top));
    let mut out: Vec<_> = bottoms.into_iter().chain(tops).flatten().collect();

    // Skin well inside the clothes is never seen, and could only show through in a deep bend.
    const HIDDEN: f32 = 0.050;
    let hidden: Vec<bool> = body
        .vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let q = Vec3::from_array(v.pos);
            top(q, i).max(bottom(q, i)) > HIDDEN * s
        })
        .collect();
    let mut kept = Vec::with_capacity(body.indices.len());
    for tri in body.indices.as_chunks::<3>().0 {
        if !tri.iter().all(|&i| hidden[usize::from(i)]) {
            kept.extend_from_slice(tri);
        }
    }
    body.indices = kept;
    for (i, v) in body.vertices.iter_mut().enumerate() {
        let q = Vec3::from_array(v.pos);
        let covered = top(q, i).max(bottom(q, i));
        let mut q =
            q - Vec3::from_array(v.normal) * (TUCK * s * smoothstep(0.004 * s, 0.026 * s, covered));
        if shod {
            // The foot stands on the insole.
            q.y = q.y.max(SOLE_HEIGHT * 0.75 * s);
        } else {
            q.y = q.y.max(0.0);
        }
        v.pos = q.to_array();
    }
    out.extend(shoes.into_iter().map(|mesh| (mesh, SurfaceMaps::default())));
    out
}

/// Width of a seam in meters, and the rows of the edge map with its groove and stitches.
const SEAM: f32 = 0.0062;
const SEAM_BAND: [f32; 2] = [0.80, 0.98];

/// Rays from outside onto the lines along which trousers are sewn.
fn trouser_seams(lm: &Landmarks) -> Vec<Vec<(Vec3, Vec3)>> {
    let s = lm.s;
    let ray = |x: f32, ref_y: f32, back: bool| {
        let from = lm.torso(x, ref_y, if back { -0.40 } else { 0.40 });
        (from, Vec3::new(from.x, from.y, 0.0))
    };
    // Corners of a line, joined by points close enough to follow the cloth.
    let line = |corners: &[[f32; 2]], side: f32, back: bool| {
        let mut out = Vec::new();
        for pair in corners.windows(2) {
            let ([x0, y0], [x1, y1]) = (pair[0], pair[1]);
            let steps = 6;
            // The corner itself belongs to the line before.
            for i in usize::from(!out.is_empty())..=steps {
                let t = i as f32 / steps as f32;
                out.push(ray(side * (x0 + (x1 - x0) * t), y0 + (y1 - y0) * t, back));
            }
        }
        out
    };
    let mut out = vec![
        line(&[[0.002, 1.030], [0.002, 0.868]], 1.0, false),
        line(
            &[
                [0.034, 1.030],
                [0.034, 0.935],
                [0.024, 0.905],
                [0.004, 0.892],
            ],
            1.0,
            false,
        ),
        line(&[[0.002, 1.030], [0.002, 0.875]], 1.0, true),
    ];
    for (side, leg) in lm.legs.iter().enumerate() {
        let x = side_sign(side);
        // Down the outside of the leg.
        out.push(
            (0..=48)
                .map(|i| {
                    let top = lm.torso_y(1.030);
                    let y = top + (leg.ankle.y + 0.024 * s - top) * i as f32 / 48.0;
                    let axis = Vec3::new(leg.hip.x, y, -0.008 * s);
                    (axis + Vec3::X * (x * 0.4 * s), axis)
                })
                .collect(),
        );
        // Opening of the front pocket, and the patch pocket behind.
        out.push(line(
            &[
                [0.075, 1.022],
                [0.082, 0.975],
                [0.104, 0.950],
                [0.140, 0.942],
            ],
            x,
            false,
        ));
        out.push(line(
            &[
                [0.042, 0.968],
                [0.046, 0.862],
                [0.083, 0.842],
                [0.120, 0.866],
                [0.124, 0.974],
                [0.042, 0.968],
            ],
            x,
            true,
        ));
        out.push(line(
            &[[0.002, 0.985], [0.080, 1.000], [0.140, 1.012]],
            x,
            true,
        ));
    }
    out
}

/// Rays onto the line where a sleeve is set in, around the shoulder.
fn armhole(lm: &Landmarks, arm: &ArmJoints) -> Vec<(Vec3, Vec3)> {
    let s = lm.s;
    let axis = (arm.elbow - arm.shoulder).normalize_or(Vec3::NEG_Y);
    // Tilted from square to the arm towards the vertical cut of a shirt.
    let axis = axis.lerp(Vec3::X * axis.x.signum(), 0.55).normalize();
    let center = arm.shoulder + axis * (0.006 * s);
    let up = Vec3::Z.cross(axis).normalize_or(Vec3::Y);
    (0..=40)
        .map(|i| {
            // Open below, in the armpit.
            let (sin, cos) = (std::f32::consts::TAU * i as f32 / 40.0).sin_cos();
            let out = up * cos + Vec3::Z * sin;
            (center + out * (0.20 * s), center)
        })
        .collect()
}

/// Map coordinates of a panel (`part` 0) or an edge (`part` 1), from meters along and up the cloth
/// and to its edge.
fn panel_uv(part: usize, along: f32, up: f32, inset: f32, collar: bool) -> [f32; 2] {
    if part == 0 {
        return [along / TILE, -up / TILE];
    }
    let inwards = (inset / TRIM).clamp(0.0, 1.0) * 0.48 + 0.01;
    // The fold behind the edge continues it, so that no triangle loses its orientation.
    let fold = (inset / TRIM).min(0.0) * 0.05;
    [
        along / TILE,
        inwards + fold + if collar { 0.0 } else { 0.5 },
    ]
}

/// Share of the skin weights that belongs to the left and to the right arm.
fn arm_weights(joints: &[u16; 4], weights: &[f32; 4]) -> [f32; 2] {
    let mut share = [0.0; 2];
    for (&bone, &w) in joints.iter().zip(weights) {
        let bone = usize::from(bone);
        for side in [0, 1] {
            let [_, upper, .., hand] = B_ARM[side];
            let fingers = super::rig::finger_bone(side, 0, 0)..=super::rig::finger_bone(side, 4, 2);
            if (upper..=hand).contains(&bone) || fingers.contains(&bone) {
                share[side] += w;
            }
        }
    }
    share
}

/// Position of `q` along the arm: `0.0` at the shoulder, `1.0` at the elbow, `2.0` at the wrist.
fn along_arm(arm: &ArmJoints, q: Vec3) -> f32 {
    let upper = arm.elbow - arm.shoulder;
    let t = (q - arm.shoulder).dot(upper) / upper.length_squared();
    if t < 1.0 {
        return t;
    }
    let fore = arm.wrist - arm.elbow;
    1.0 + ((q - arm.elbow).dot(fore) / fore.length_squared()).max(0.0)
}

/// Signed distance in meters from `q` to the edge of the top, positive below it.
fn top_coverage(style: TopStyle, lm: &Landmarks, q: Vec3, arm: [f32; 2]) -> f32 {
    let s = lm.s;
    let side = usize::from(q.x > 0.0);
    let joints = &lm.arms[side];
    // Measured across the arm, where the weights blend, sleeve and trunk are both covered.
    if arm[side] > 0.5 || q.x.abs() > 0.30 * s {
        let end = match style {
            TopStyle::Tank => 0.0,
            TopStyle::Tee => 0.56,
            TopStyle::LongSleeve => 1.93,
        };
        if end > 0.0 {
            return (end - along_arm(joints, q)) * 0.27 * s;
        }
    }
    let (y, z) = (lm.ref_torso_y(q.y), q.z / s);
    if y > 1.52 || q.y > lm.chin_y - 0.030 * s {
        return -s;
    }
    // The neck hole is a ring around the neck that drops towards the chest.
    let neckline = match style {
        TopStyle::Tank => {
            let around = (q.x / s).hypot(z + 0.026) - 0.086;
            around.max(1.395 - y).min(1.476 - 0.90 * z - y)
        }
        // A tilted plane cuts the neck in a ring.
        TopStyle::Tee | TopStyle::LongSleeve => {
            let around = (q.x / s).hypot(z + 0.030) - 0.078;
            let below = 1.450 - 0.48 * z - y;
            // Blended, so that the ring has no corners where it leaves the plane.
            let apart = (0.5 + 0.5 * (around - below) / 0.030).clamp(0.0, 1.0);
            below + (around - below) * apart + 0.030 * apart * (1.0 - apart)
        }
    };
    let mut inside = neckline.min(y - 0.930);
    if style == TopStyle::Tank {
        let strap = joints.shoulder.x.abs() / s - 0.050;
        let armhole = strap + 0.085 * smoothstep(1.375, 1.270, y);
        inside = inside.min(armhole - q.x.abs() / s);
    }
    inside * s
}

/// Signed distance in meters from `q` to the edge of the bottom, positive below it.
fn bottom_coverage(style: BottomStyle, lm: &Landmarks, q: Vec3) -> f32 {
    let s = lm.s;
    let leg = &lm.legs[0];
    let hem = match style {
        BottomStyle::Shorts => leg.knee.y + 0.22 * (leg.hip.y - leg.knee.y),
        BottomStyle::Trousers => leg.ankle.y + 0.004 * s,
    };
    (lm.torso_y(1.035) - q.y).min(q.y - hem)
}

fn fabric(hex: u32, roughness: f32, sheen: f32) -> StandardMaterial {
    let mut mat = StandardMaterial::from_hex(hex)
        .with_roughness(roughness)
        .with_metallic(0.0)
        .with_double_sided(true);
    mat.sheen = sheen;
    mat.sheen_roughness = 0.50;
    mat.sheen_color = mix_rgb(hex_to_linear(hex), [1.0, 1.0, 1.0], 0.25);
    mat
}

/// Upper and sole of a pair of low sneakers.
fn sneakers(p: &HumanoidBodyParams, lm: &Landmarks, skeleton: &Skeleton) -> Vec<SkinnedMesh> {
    let s = lm.s;
    let mut upper = SdfField::new();
    let mut sole = SdfField::new();
    for (side, leg) in lm.legs.iter().enumerate() {
        let x = side_sign(side);
        let turn = Quat::from_rotation_y(x * 0.10);
        let origin = Vec3::new(leg.ankle.x, 0.0, leg.ankle.z);
        let at = |out: f32, y: f32, z: f32| origin + turn * (Vec3::new(x * out, y, z) * s);
        // (t, outer, inner, above, below)
        #[rustfmt::skip]
        const UPPER: [[f32; 5]; 7] = [
            [0.00, 0.034, 0.034, 0.050, 0.022],
            [0.15, 0.038, 0.037, 0.056, 0.022],
            [0.38, 0.041, 0.038, 0.050, 0.022],
            [0.58, 0.047, 0.042, 0.032, 0.022],
            [0.78, 0.052, 0.048, 0.017, 0.022],
            [0.92, 0.050, 0.049, 0.010, 0.022],
            [1.00, 0.044, 0.045, 0.006, 0.022],
        ];
        let loft = |rows: &[[f32; 5]], y: f32, z: [f32; 2], exponent: f32| {
            let sections: Vec<_> = rows
                .iter()
                .map(|&[t, outer, inner, above, below]| {
                    let (plus, minus) = if x > 0.0 {
                        (outer, inner)
                    } else {
                        (inner, outer)
                    };
                    LoftSection::new(t, plus * s, minus * s, above * s, below * s)
                        .with_exponent(exponent)
                })
                .collect();
            Loft::new(at(0.0, y, z[0]), at(0.0, y, z[1]), Vec3::Y, &sections)
        };
        upper.add_union(
            loft(&UPPER, 0.036, [-0.034, 0.150], 2.4).with_caps(0.032 * s, 0.030 * s),
            0.01 * s,
        );
        // Collar around the ankle, and the tongue in front of it.
        upper.add_union(
            Loft::new(
                at(0.0, 0.060, -0.004),
                at(0.0, 0.100, -0.006),
                Vec3::Z,
                &[
                    LoftSection::new(0.0, 0.042 * s, 0.042 * s, 0.050 * s, 0.050 * s),
                    LoftSection::new(1.0, 0.040 * s, 0.040 * s, 0.045 * s, 0.050 * s),
                ],
            )
            .with_caps(0.01 * s, 0.006 * s),
            0.020 * s,
        );
        upper.add_union(
            SdfPrimitive::tapered_capsule(
                at(0.0, 0.092, 0.036),
                at(0.0, 0.046, 0.092),
                0.016 * s,
                0.018 * s,
            ),
            0.018 * s,
        );
        #[rustfmt::skip]
        const SOLE: [[f32; 5]; 6] = [
            [0.00, 0.037, 0.037, 0.014, 0.013],
            [0.18, 0.040, 0.039, 0.014, 0.013],
            [0.42, 0.042, 0.038, 0.013, 0.013],
            [0.70, 0.053, 0.048, 0.012, 0.013],
            [0.90, 0.053, 0.051, 0.012, 0.013],
            [1.00, 0.047, 0.047, 0.013, 0.012],
        ];
        sole.add_union(
            loft(&SOLE, 0.013, [-0.036, 0.152], 4.0).with_caps(0.036 * s, 0.034 * s),
            0.002 * s,
        );
        for row in 0..5 {
            let t = row as f32 / 4.0;
            let (y, z) = (0.101 - 0.030 * t, 0.046 + 0.044 * t);
            sole.add_union(
                SdfPrimitive::capsule(
                    at(-0.016, y - 0.004, z - 0.002),
                    at(0.016, y - 0.004, z - 0.002),
                    0.0032 * s,
                ),
                0.001 * s,
            );
        }
    }

    let hex = p.outfit.footwear_hex;
    let light = |c: f32| (c * 1.6 + 0.12).min(0.80);
    let mut trim = StandardMaterial::from_hex(hex).with_roughness(0.62);
    trim.color = hex_to_linear(hex).map(light);
    [
        ("humanoid_shoes", upper, 0.0075, fabric(hex, 0.68, 0.15)),
        ("humanoid_soles", sole, 0.0045, trim),
    ]
    .into_iter()
    .map(|(name, field, voxel, material)| {
        let surface = extract_surface_nets(
            &field,
            &SurfaceNetsConfig::new()
                .with_voxel_size(voxel * s)
                .with_smoothing_iterations(1)
                .with_iso_projection(0.9),
        );
        let (joints, weights) = surface
            .mesh
            .vertices
            .iter()
            .map(|v| foot_weights(lm, Vec3::from_array(v.pos)))
            .unzip();
        SkinnedMesh::new(surface.mesh, joints, weights, skeleton.clone(), material)
            .with_name(name)
            .with_skinning_mode(SkinningMode::DualQuaternion)
    })
    .collect()
}

/// Weights of a stiff shoe that bends at the ball of the foot and gives at the collar.
fn foot_weights(lm: &Landmarks, q: Vec3) -> ([u16; 4], [f32; 4]) {
    let s = lm.s;
    let side = usize::from(q.x > 0.0);
    let [_, calf, foot, toe] = B_LEG[side].map(|b| b as u16);
    let leg = &lm.legs[side];
    let toes = smoothstep(-0.018 * s, 0.022 * s, q.z - leg.ball.z);
    let shaft = 0.6 * smoothstep(0.004 * s, 0.040 * s, q.y - leg.ankle.y);
    strongest_four(&mut [
        (foot, (1.0 - toes) * (1.0 - shaft)),
        (toe, toes),
        (calf, (1.0 - toes) * shaft),
    ])
}
