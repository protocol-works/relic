//! Sculpted indigo tunic/trousers/hood and espresso leather boots/bracers/belt sub-meshes.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use relic_core::glam::{Quat, Vec3};
use relic_core::{StandardMaterial, Vertex};

use super::{
    ProfileRing, SkinBuilder, SkinWeight, SkinnedSubmesh, append_arched_shell, append_ellipsoid,
    append_lofted_rings, dual_bone, single_bone,
};
use crate::feature::character_rig::{
    ANKLE_HEIGHT, B_CHEST, B_HEAD, B_HIPS, B_L_CALF, B_L_FOOT, B_L_FOREARM, B_L_HAND, B_L_THIGH,
    B_L_TWIST, B_L_UPPER_ARM, B_NECK, B_R_CALF, B_R_FOOT, B_R_FOREARM, B_R_HAND, B_R_THIGH,
    B_R_TWIST, B_R_UPPER_ARM, B_SPINE, BONE_COUNT,
};

type TorsoSpec = (f32, f32, f32, f32, SkinWeight);
type LimbSpec = (Vec3, f32, f32, SkinWeight);
type BootShaftSpec = (f32, f32, f32, f32, SkinWeight);

/// Appends a double-sided parabolic swallowtail coat-skirt from the waist belt (`y = 1.03`) around
/// the outer hips and back (`y = 0.72`), keeping the front of the thighs cleanly open while the
/// curved side/back tails flex smoothly with each stride.
fn append_split_coat_skirt(out: &mut SkinBuilder) {
    const COLS: u16 = 28;
    const ROWS: u16 = 8;
    let c_len = usize::from(COLS + 1);
    let r_len = usize::from(ROWS + 1);

    let theta_start = 0.92_f32;
    let theta_end = TAU - 0.92_f32;

    for &(radial_off, inward) in &[(0.0_f32, false), (-0.009_f32, true)] {
        let mut grid = vec![Vec3::ZERO; r_len * c_len];
        let mut skins = Vec::with_capacity(r_len * c_len);

        for r in 0..=ROWS {
            let v = f32::from(r) / f32::from(ROWS);
            for c in 0..=COLS {
                let u = f32::from(c) / f32::from(COLS);
                let theta = theta_start + (theta_end - theta_start) * u;
                let (st, ct) = theta.sin_cos();

                let arch = (u * PI).sin();
                let drop = 0.035 + 0.275 * arch.powf(0.65);
                let y = 1.032 - v * drop;

                let flare = 1.0 + 0.30 * v * arch.sqrt();
                let pleat = (u * 5.0 * PI).sin() * (0.007 * v * arch);
                let rx = 0.132 * flare + radial_off + pleat;
                let rz = 0.104 * flare + radial_off + pleat - 0.018 * v * (-ct).max(0.0);
                grid[usize::from(r) * c_len + usize::from(c)] = Vec3::new(st * rx, y, ct * rz);

                let thigh_share = (v * 0.42 * st.abs()).clamp(0.0, 0.42);
                let skin = if st < -0.05 {
                    dual_bone(B_HIPS, B_L_THIGH, thigh_share)
                } else if st > 0.05 {
                    dual_bone(B_HIPS, B_R_THIGH, thigh_share)
                } else {
                    single_bone(B_HIPS)
                };
                skins.push(skin);
            }
        }

        let base = out.verts.len() as u16;
        for r in 0..r_len {
            let rp = r.saturating_sub(1);
            let rn = (r + 1).min(r_len - 1);
            let v = r as f32 / f32::from(ROWS);
            for c in 0..c_len {
                let cp = c.saturating_sub(1);
                let cn = (c + 1).min(c_len - 1);
                let u = c as f32 / f32::from(COLS);
                let p = grid[r * c_len + c];
                let dp_du = grid[r * c_len + cn] - grid[r * c_len + cp];
                let dp_dv = grid[rn * c_len + c] - grid[rp * c_len + c];
                let radial_hint = Vec3::new(p.x, 0.0, p.z);
                let mut n = dp_du.cross(dp_dv);
                if n.dot(radial_hint) < 0.0 {
                    n = -n;
                }
                if inward {
                    n = -n;
                }
                let n = n.try_normalize().unwrap_or(Vec3::Z);
                let skin = skins[r * c_len + c];
                out.verts.push(Vertex {
                    pos: p.to_array(),
                    normal: n.to_array(),
                    uv: [u * 2.0, v],
                });
                out.joints.push(skin.0);
                out.weights.push(skin.1);
            }
        }

        let stride = COLS + 1;
        let p0 = Vec3::from_array(out.verts[usize::from(base + stride + 2)].pos);
        let p1 = Vec3::from_array(out.verts[usize::from(base + stride + 3)].pos);
        let p2 = Vec3::from_array(out.verts[usize::from(base + 2 * stride + 2)].pos);
        let n0 = Vec3::from_array(out.verts[usize::from(base + stride + 2)].normal);
        let flip = (p1 - p0).cross(p2 - p0).dot(n0) < 0.0;
        for r in 0..ROWS {
            for c in 0..COLS {
                let i0 = base + r * stride + c;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                if flip {
                    out.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                } else {
                    out.indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
                }
            }
        }
    }
}

/// Indigo-slate fabric body: continuous lofted torso + tailored split coat-skirt + trousers +
/// sleeves + wide-peaked explorer hood.
pub(super) fn build_tunic_submesh(
    bind: &[Vec3; BONE_COUNT],
    mat: StandardMaterial,
) -> SkinnedSubmesh {
    let mut b = SkinBuilder::default();

    let torso_profiles: [TorsoSpec; 11] = [
        (0.90, 0.118, 0.092, 0.000, single_bone(B_HIPS)),
        (0.96, 0.136, 0.104, 0.000, dual_bone(B_HIPS, B_SPINE, 0.18)),
        (1.04, 0.124, 0.096, 0.004, dual_bone(B_HIPS, B_SPINE, 0.62)),
        (1.14, 0.128, 0.099, 0.006, dual_bone(B_SPINE, B_CHEST, 0.25)),
        (1.25, 0.154, 0.115, 0.010, dual_bone(B_SPINE, B_CHEST, 0.72)),
        (1.36, 0.176, 0.126, 0.008, single_bone(B_CHEST)),
        (1.45, 0.184, 0.118, 0.000, single_bone(B_CHEST)),
        (1.50, 0.138, 0.092, -0.004, dual_bone(B_CHEST, B_NECK, 0.35)),
        (1.54, 0.072, 0.068, 0.000, dual_bone(B_CHEST, B_NECK, 0.80)),
        (1.59, 0.058, 0.058, 0.005, dual_bone(B_NECK, B_HEAD, 0.45)),
        (1.64, 0.054, 0.055, 0.010, single_bone(B_HEAD)),
    ];
    let torso_rings: Vec<ProfileRing> = torso_profiles
        .iter()
        .enumerate()
        .map(|(idx, &(y, rx, rz, z, skin))| ProfileRing {
            center: Vec3::new(0.0, y, z),
            rot: Quat::IDENTITY,
            rx,
            rz,
            joints: skin.0,
            weights: skin.1,
            v_uv: idx as f32 / (torso_profiles.len() - 1) as f32 * 2.2,
        })
        .collect();
    append_lofted_rings(&mut b, &torso_rings, 20, true);

    append_ellipsoid(
        &mut b,
        bind[B_HIPS] - Vec3::new(0.0, 0.035, 0.0),
        Quat::IDENTITY,
        Vec3::new(0.146, 0.088, 0.104),
        single_bone(B_HIPS),
        10,
        16,
    );

    append_split_coat_skirt(&mut b);

    let sash_specs: [(f32, f32, f32, f32); 4] = [
        (1.02, 0.046, 0.010, 0.108),
        (0.95, 0.050, 0.010, 0.114),
        (0.86, 0.046, 0.009, 0.116),
        (0.81, 0.024, 0.008, 0.114),
    ];
    let sash_rings: Vec<ProfileRing> = sash_specs
        .iter()
        .enumerate()
        .map(|(i, &(y, rx, rz, z))| ProfileRing {
            center: Vec3::new(0.0, y, z),
            rot: Quat::IDENTITY,
            rx,
            rz,
            joints: single_bone(B_HIPS).0,
            weights: single_bone(B_HIPS).1,
            v_uv: i as f32 * 0.25,
        })
        .collect();
    append_lofted_rings(&mut b, &sash_rings, 12, true);

    for &(side, thigh, calf, foot) in &[
        (-1.0_f32, B_L_THIGH, B_L_CALF, B_L_FOOT),
        (1.0_f32, B_R_THIGH, B_R_CALF, B_R_FOOT),
    ] {
        let p_hip = bind[thigh];
        let p_knee = bind[calf];
        let p_ank = bind[foot];
        let leg_specs: [LimbSpec; 10] = [
            (
                p_hip + Vec3::new(-side * 0.025, 0.085, 0.0),
                0.052,
                0.066,
                dual_bone(B_HIPS, thigh, 0.18),
            ),
            (
                p_hip + Vec3::new(-side * 0.008, 0.038, 0.0),
                0.078,
                0.084,
                dual_bone(B_HIPS, thigh, 0.62),
            ),
            (p_hip, 0.088, 0.092, single_bone(thigh)),
            (p_hip.lerp(p_knee, 0.35), 0.084, 0.088, single_bone(thigh)),
            (
                p_hip.lerp(p_knee, 0.72),
                0.070,
                0.073,
                dual_bone(thigh, calf, 0.18),
            ),
            (p_knee, 0.064, 0.067, dual_bone(thigh, calf, 0.50)),
            (
                p_knee.lerp(p_ank, 0.26),
                0.070,
                0.073,
                dual_bone(thigh, calf, 0.88),
            ),
            (p_knee.lerp(p_ank, 0.56), 0.061, 0.063, single_bone(calf)),
            (
                p_knee.lerp(p_ank, 0.84),
                0.050,
                0.052,
                dual_bone(calf, foot, 0.25),
            ),
            (p_ank, 0.046, 0.048, dual_bone(calf, foot, 0.60)),
        ];
        let leg_rings: Vec<ProfileRing> = leg_specs
            .iter()
            .enumerate()
            .map(|(i, &(c, rx, rz, skin))| ProfileRing {
                center: c,
                rot: Quat::IDENTITY,
                rx,
                rz,
                joints: skin.0,
                weights: skin.1,
                v_uv: i as f32 * 0.25,
            })
            .collect();
        append_lofted_rings(&mut b, &leg_rings, 14, true);
    }

    for &(side, upper, fore, twist) in &[
        (-1.0_f32, B_L_UPPER_ARM, B_L_FOREARM, B_L_TWIST),
        (1.0_f32, B_R_UPPER_ARM, B_R_FOREARM, B_R_TWIST),
    ] {
        let p_sh = bind[upper];
        let p_el = bind[fore];
        let p_tw = bind[twist];
        let arm_specs: [LimbSpec; 8] = [
            (
                p_sh + Vec3::new(-side * 0.045, 0.015, 0.0),
                0.066,
                0.066,
                dual_bone(B_CHEST, upper, 0.55),
            ),
            (p_sh, 0.068, 0.068, single_bone(upper)),
            (p_sh.lerp(p_el, 0.40), 0.058, 0.058, single_bone(upper)),
            (
                p_sh.lerp(p_el, 0.80),
                0.051,
                0.052,
                dual_bone(upper, fore, 0.22),
            ),
            (p_el, 0.049, 0.050, dual_bone(upper, fore, 0.50)),
            (
                p_el.lerp(p_tw, 0.35),
                0.053,
                0.054,
                dual_bone(upper, fore, 0.88),
            ),
            (p_tw, 0.047, 0.048, dual_bone(fore, twist, 0.60)),
            (
                p_tw + Vec3::new(0.0, -0.08, 0.004),
                0.042,
                0.043,
                single_bone(twist),
            ),
        ];
        let arm_rings: Vec<ProfileRing> = arm_specs
            .iter()
            .enumerate()
            .map(|(i, &(c, rx, rz, skin))| ProfileRing {
                center: c,
                rot: Quat::IDENTITY,
                rx,
                rz,
                joints: skin.0,
                weights: skin.1,
                v_uv: i as f32 * 0.22,
            })
            .collect();
        append_lofted_rings(&mut b, &arm_rings, 14, true);
    }

    let head_c = bind[B_HEAD] + Vec3::new(0.0, 0.086, -0.006);
    append_arched_shell(
        &mut b,
        head_c,
        Quat::from_rotation_x(-0.10),
        Vec3::new(0.136, 0.150, 0.148),
        (0.72, TAU - 0.72),
        (0.06, 2.52),
        0.10,
        single_bone(B_HEAD),
        12,
        18,
    );
    append_arched_shell(
        &mut b,
        head_c,
        Quat::from_rotation_x(-0.12),
        Vec3::new(0.137, 0.152, 0.152),
        (-0.76, 0.76),
        (0.06, 1.05),
        0.10,
        single_bone(B_HEAD),
        6,
        12,
    );
    append_ellipsoid(
        &mut b,
        head_c + Vec3::new(0.0, 0.028, -0.042),
        Quat::from_rotation_x(0.38),
        Vec3::new(0.112, 0.108, 0.148),
        single_bone(B_HEAD),
        10,
        16,
    );
    append_ellipsoid(
        &mut b,
        bind[B_NECK] + Vec3::new(0.0, 0.012, -0.008),
        Quat::from_rotation_x(0.10),
        Vec3::new(0.140, 0.052, 0.128),
        dual_bone(B_CHEST, B_NECK, 0.55),
        8,
        16,
    );

    b.finish("wayfarer-tunic", mat)
}

/// Espresso leather gear: sculpted rounded boots, gauntlet bracers, gloved hands, belt, proud
/// diagonal baldric band, and shadowed inner cowl face mask.
pub(super) fn build_leather_submesh(
    bind: &[Vec3; BONE_COUNT],
    mat: StandardMaterial,
) -> SkinnedSubmesh {
    let mut b = SkinBuilder::default();

    append_ellipsoid(
        &mut b,
        bind[B_HEAD] + Vec3::new(0.0, 0.080, 0.006),
        Quat::IDENTITY,
        Vec3::new(0.096, 0.110, 0.098),
        single_bone(B_HEAD),
        10,
        16,
    );

    let belt_skin_a = dual_bone(B_HIPS, B_SPINE, 0.45);
    let belt_skin_b = dual_bone(B_HIPS, B_SPINE, 0.65);
    let belt_rings = [
        ProfileRing {
            center: Vec3::new(0.0, 1.015, 0.002),
            rot: Quat::IDENTITY,
            rx: 0.136,
            rz: 0.108,
            joints: belt_skin_a.0,
            weights: belt_skin_a.1,
            v_uv: 0.0,
        },
        ProfileRing {
            center: Vec3::new(0.0, 1.072, 0.004),
            rot: Quat::IDENTITY,
            rx: 0.132,
            rz: 0.105,
            joints: belt_skin_b.0,
            weights: belt_skin_b.1,
            v_uv: 0.35,
        },
    ];
    append_lofted_rings(&mut b, &belt_rings, 20, true);

    append_ellipsoid(
        &mut b,
        Vec3::new(0.142, 1.032, -0.025),
        Quat::from_rotation_z(-0.12),
        Vec3::new(0.024, 0.046, 0.042),
        dual_bone(B_HIPS, B_SPINE, 0.45),
        7,
        12,
    );

    let baldric_rot = Quat::from_rotation_z(0.56);
    let baldric_rings = [
        ProfileRing {
            center: Vec3::new(-0.006, 1.265, 0.008) + baldric_rot * Vec3::new(0.0, -0.017, 0.0),
            rot: baldric_rot,
            rx: 0.218,
            rz: 0.142,
            joints: single_bone(B_CHEST).0,
            weights: single_bone(B_CHEST).1,
            v_uv: 0.0,
        },
        ProfileRing {
            center: Vec3::new(-0.006, 1.265, 0.008) + baldric_rot * Vec3::new(0.0, 0.017, 0.0),
            rot: baldric_rot,
            rx: 0.220,
            rz: 0.143,
            joints: single_bone(B_CHEST).0,
            weights: single_bone(B_CHEST).1,
            v_uv: 0.25,
        },
    ];
    append_lofted_rings(&mut b, &baldric_rings, 24, false);

    for &(side, fore, twist, hand) in &[
        (-1.0_f32, B_L_FOREARM, B_L_TWIST, B_L_HAND),
        (1.0_f32, B_R_FOREARM, B_R_TWIST, B_R_HAND),
    ] {
        let p_el = bind[fore];
        let p_tw = bind[twist];
        let p_wr = bind[hand];
        let bracer_specs: [LimbSpec; 4] = [
            (
                p_el.lerp(p_tw, 0.45),
                0.058,
                0.059,
                dual_bone(fore, twist, 0.30),
            ),
            (p_tw, 0.053, 0.054, dual_bone(fore, twist, 0.75)),
            (
                p_tw.lerp(p_wr, 0.75),
                0.048,
                0.050,
                dual_bone(twist, hand, 0.35),
            ),
            (p_wr, 0.052, 0.053, dual_bone(twist, hand, 0.80)),
        ];
        let bracer_rings: Vec<ProfileRing> = bracer_specs
            .iter()
            .enumerate()
            .map(|(i, &(c, rx, rz, skin))| ProfileRing {
                center: c,
                rot: Quat::IDENTITY,
                rx,
                rz,
                joints: skin.0,
                weights: skin.1,
                v_uv: i as f32 * 0.25,
            })
            .collect();
        append_lofted_rings(&mut b, &bracer_rings, 14, true);

        append_ellipsoid(
            &mut b,
            p_wr + Vec3::new(0.0, -0.042, 0.006),
            Quat::IDENTITY,
            Vec3::new(0.036, 0.048, 0.026),
            single_bone(hand),
            8,
            12,
        );
        append_ellipsoid(
            &mut b,
            p_wr + Vec3::new(-side * 0.006, -0.082, 0.016),
            Quat::from_rotation_x(-0.35),
            Vec3::new(0.032, 0.034, 0.024),
            single_bone(hand),
            7,
            10,
        );
        append_ellipsoid(
            &mut b,
            p_wr + Vec3::new(-side * 0.028, -0.038, 0.024),
            Quat::from_rotation_z(side * 0.45),
            Vec3::new(0.016, 0.030, 0.016),
            single_bone(hand),
            6,
            10,
        );
    }

    for &(calf, foot) in &[(B_L_CALF, B_L_FOOT), (B_R_CALF, B_R_FOOT)] {
        let ank = bind[foot];
        let sole_y = ank.y - ANKLE_HEIGHT;

        let shaft_specs: [BootShaftSpec; 5] = [
            (0.165, 0.071, 0.074, 0.000, dual_bone(calf, foot, 0.18)),
            (0.125, 0.074, 0.077, 0.002, dual_bone(calf, foot, 0.35)),
            (0.112, 0.060, 0.063, 0.002, dual_bone(calf, foot, 0.55)),
            (0.035, 0.056, 0.064, 0.006, dual_bone(calf, foot, 0.90)),
            (-0.030, 0.058, 0.074, 0.014, single_bone(foot)),
        ];
        let shaft_rings: Vec<ProfileRing> = shaft_specs
            .iter()
            .enumerate()
            .map(|(i, &(dy, rx, rz, dz, skin))| ProfileRing {
                center: Vec3::new(ank.x, ank.y + dy, ank.z + dz),
                rot: Quat::IDENTITY,
                rx,
                rz,
                joints: skin.0,
                weights: skin.1,
                v_uv: i as f32 * 0.2,
            })
            .collect();
        append_lofted_rings(&mut b, &shaft_rings, 14, true);

        let foot_rot = Quat::from_rotation_x(FRAC_PI_2);
        let foot_specs: [(f32, f32, f32, f32); 6] = [
            (-0.068, sole_y + 0.044, 0.046, 0.042),
            (-0.025, sole_y + 0.048, 0.056, 0.048),
            (0.035, sole_y + 0.046, 0.058, 0.046),
            (0.095, sole_y + 0.038, 0.057, 0.038),
            (0.142, sole_y + 0.030, 0.050, 0.030),
            (0.168, sole_y + 0.024, 0.032, 0.022),
        ];
        let foot_rings: Vec<ProfileRing> = foot_specs
            .iter()
            .enumerate()
            .map(|(i, &(dz, y, rx, ry))| ProfileRing {
                center: Vec3::new(ank.x, y, ank.z + dz),
                rot: foot_rot,
                rx,
                rz: ry,
                joints: single_bone(foot).0,
                weights: single_bone(foot).1,
                v_uv: i as f32 * 0.2,
            })
            .collect();
        append_lofted_rings(&mut b, &foot_rings, 14, true);

        let sole_rings = [
            ProfileRing {
                center: Vec3::new(ank.x, sole_y + 0.002, ank.z + 0.048),
                rot: Quat::IDENTITY,
                rx: 0.059,
                rz: 0.122,
                joints: single_bone(foot).0,
                weights: single_bone(foot).1,
                v_uv: 0.0,
            },
            ProfileRing {
                center: Vec3::new(ank.x, sole_y + 0.020, ank.z + 0.048),
                rot: Quat::IDENTITY,
                rx: 0.060,
                rz: 0.124,
                joints: single_bone(foot).0,
                weights: single_bone(foot).1,
                v_uv: 0.15,
            },
        ];
        append_lofted_rings(&mut b, &sole_rings, 16, true);
    }

    b.finish("wayfarer-leather", mat)
}
