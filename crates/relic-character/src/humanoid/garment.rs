//! Clothes: tops and bottoms cut from the body surface, and sneakers built around the foot.

use glam::{Quat, Vec3};
use relic_core::color::mix_rgb;
use relic_core::math::smoothstep;
use relic_core::{MeshData, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial};

use super::landmarks::{ArmJoints, Landmarks, side_sign};
use super::params::{BottomStyle, Footwear, HumanoidBodyParams, TopStyle};
use super::rig::{B_ARM, B_LEG};
use super::sheet::Sheet;
use crate::character::hex_to_linear;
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
) -> Vec<SkinnedMesh> {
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

    let mut out = Vec::with_capacity(5);
    if let Some(mut sheet) = Sheet::cut(body, binding, bottom) {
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
        sheet.drape(14, |q| 0.7 * clearance(q.skin.y));
        sheet.close_rim(0.0025 * s);
        out.push(sheet.into_skinned(
            "humanoid_bottom",
            skeleton,
            fabric(p.outfit.bottom_hex, 0.82, 0.35),
        ));
    }
    if let Some(mut sheet) = Sheet::cut(body, binding, top) {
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
        sheet.drape(18, |q| 0.75 * clearance(q.skin));
        sheet.close_rim(0.0025 * s);
        out.push(sheet.into_skinned(
            "humanoid_top",
            skeleton,
            fabric(p.outfit.top_hex, 0.86, 0.45),
        ));
    }

    let shod = p.outfit.footwear == Footwear::Sneakers;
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
    if shod {
        out.extend(sneakers(p, lm, skeleton));
    }
    out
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
    if y > 1.52 {
        return -s;
    }
    // The neck hole is a ring around the neck that drops towards the chest.
    let (radius, plane) = match style {
        TopStyle::Tank => (0.086, 1.476 - 0.90 * z),
        TopStyle::Tee | TopStyle::LongSleeve => (0.069, 1.474 - 0.42 * z),
    };
    let around = (q.x / s).hypot(z + 0.026) - radius;
    let mut inside = around.max(1.395 - y).min(plane - y).min(y - 0.930);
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
