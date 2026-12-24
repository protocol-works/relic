//! Burnished-gold armor/trim, glowing amber-gold eyes, and 5-bone pleated crimson velvet cloak.

use std::f32::consts::PI;

use relic_core::glam::{Quat, Vec3};
use relic_core::{StandardMaterial, Vertex};

use super::{
    SkinBuilder, SkinnedSubmesh, append_arched_shell, append_ellipsoid, dual_bone, single_bone,
};
use crate::feature::character_rig::{
    B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4, B_CHEST, B_HEAD, B_HIPS, B_L_CALF, B_L_FOOT,
    B_L_FOREARM, B_L_HAND, B_L_TWIST, B_L_UPPER_ARM, B_R_CALF, B_R_FOOT, B_R_FOREARM, B_R_HAND,
    B_R_TWIST, B_R_UPPER_ARM, B_SPINE, BONE_COUNT,
};

/// Burnished-gold armor & trim: sleek mantle gorget, layered pauldrons, belt buckle & brow trim.
pub(super) fn build_armor_submesh(
    bind: &[Vec3; BONE_COUNT],
    mat: StandardMaterial,
) -> SkinnedSubmesh {
    let mut b = SkinBuilder::default();

    append_arched_shell(
        &mut b,
        Vec3::new(0.0, 1.41, 0.002),
        Quat::IDENTITY,
        Vec3::new(0.192, 0.128, 0.134),
        (-2.30, 2.30),
        (0.36, 0.96),
        0.10,
        single_bone(B_CHEST),
        7,
        18,
    );

    for &(side, upper) in &[(-1.0_f32, B_L_UPPER_ARM), (1.0_f32, B_R_UPPER_ARM)] {
        let sh = bind[upper];
        let pauldron_skin = dual_bone(B_CHEST, upper, 0.62);
        let tilt = Quat::from_rotation_z(-side * 0.40);
        append_arched_shell(
            &mut b,
            sh + Vec3::new(side * 0.014, 0.018, 0.0),
            tilt,
            Vec3::new(0.098, 0.092, 0.100),
            (-PI, PI),
            (0.10, 1.28),
            0.14,
            pauldron_skin,
            7,
            16,
        );
        append_arched_shell(
            &mut b,
            sh + Vec3::new(side * 0.020, -0.020, 0.0),
            tilt,
            Vec3::new(0.092, 0.080, 0.092),
            (-PI, PI),
            (0.46, 1.34),
            0.14,
            single_bone(upper),
            5,
            14,
        );
    }

    append_ellipsoid(
        &mut b,
        Vec3::new(0.0, 1.044, 0.112),
        Quat::IDENTITY,
        Vec3::new(0.040, 0.032, 0.014),
        dual_bone(B_HIPS, B_SPINE, 0.55),
        7,
        12,
    );
    append_ellipsoid(
        &mut b,
        Vec3::new(0.0, 1.445, 0.128),
        Quat::from_rotation_x(-0.22) * Quat::from_rotation_z(PI * 0.25),
        Vec3::new(0.026, 0.026, 0.012),
        single_bone(B_CHEST),
        6,
        8,
    );

    for &(fore, twist, hand) in &[
        (B_L_FOREARM, B_L_TWIST, B_L_HAND),
        (B_R_FOREARM, B_R_TWIST, B_R_HAND),
    ] {
        append_ellipsoid(
            &mut b,
            bind[fore].lerp(bind[twist], 0.48),
            Quat::IDENTITY,
            Vec3::new(0.061, 0.013, 0.062),
            dual_bone(fore, twist, 0.35),
            5,
            14,
        );
        append_ellipsoid(
            &mut b,
            bind[hand],
            Quat::IDENTITY,
            Vec3::new(0.055, 0.013, 0.056),
            dual_bone(twist, hand, 0.80),
            5,
            14,
        );
    }
    for &(calf, foot) in &[(B_L_CALF, B_L_FOOT), (B_R_CALF, B_R_FOOT)] {
        append_ellipsoid(
            &mut b,
            bind[foot] + Vec3::new(0.0, 0.125, 0.002),
            Quat::IDENTITY,
            Vec3::new(0.076, 0.013, 0.079),
            dual_bone(calf, foot, 0.35),
            5,
            14,
        );
    }

    let head_c = bind[B_HEAD] + Vec3::new(0.0, 0.086, -0.006);
    append_arched_shell(
        &mut b,
        head_c,
        Quat::from_rotation_x(-0.12),
        Vec3::new(0.139, 0.154, 0.154),
        (-0.74, 0.74),
        (0.94, 1.07),
        0.09,
        single_bone(B_HEAD),
        4,
        14,
    );

    b.finish("wayfarer-armor", mat)
}

/// Fierce expressive glowing amber-gold almond eyes inside the shadowed hood + chest medallion gem.
pub(super) fn build_eyes_submesh(
    bind: &[Vec3; BONE_COUNT],
    mat: StandardMaterial,
) -> SkinnedSubmesh {
    let mut b = SkinBuilder::default();

    for side in [-1.0_f32, 1.0_f32] {
        let eye_pos = bind[B_HEAD] + Vec3::new(side * 0.038, 0.083, 0.104);
        let eye_rot = Quat::from_rotation_y(side * 0.28) * Quat::from_rotation_z(-side * 0.18);
        append_ellipsoid(
            &mut b,
            eye_pos,
            eye_rot,
            Vec3::new(0.025, 0.011, 0.013),
            single_bone(B_HEAD),
            6,
            12,
        );
    }

    append_ellipsoid(
        &mut b,
        Vec3::new(0.0, 1.445, 0.136),
        Quat::from_rotation_x(-0.22),
        Vec3::new(0.014, 0.017, 0.010),
        single_bone(B_CHEST),
        6,
        10,
    );

    b.finish("wayfarer-eyes", mat)
}

/// Contoured 5-bone pleated royal crimson velvet cloak with exact finite-difference normals.
pub(super) fn build_cloak_submesh(
    bind: &[Vec3; BONE_COUNT],
    mat: StandardMaterial,
) -> SkinnedSubmesh {
    const COLS: u16 = 28;
    const ROWS: u16 = 20;
    let cape_bones = [B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4];
    let c_len = usize::from(COLS + 1);
    let r_len = usize::from(ROWS + 1);
    let mut grid = vec![Vec3::ZERO; r_len * c_len];
    let mut row_skins = Vec::with_capacity(r_len);

    for r in 0..=ROWS {
        let v = f32::from(r) / f32::from(ROWS);
        let seg_f = v * (cape_bones.len() - 1) as f32;
        let seg = (seg_f.floor() as usize).min(cape_bones.len() - 2);
        let frac = (seg_f - seg as f32).clamp(0.0, 1.0);
        let spine_pt = bind[cape_bones[seg]].lerp(bind[cape_bones[seg + 1]], frac);

        let skin = if r == 0 {
            dual_bone(B_CHEST, B_CAPE_0, 0.55)
        } else {
            dual_bone(cape_bones[seg], cape_bones[seg + 1], frac)
        };
        row_skins.push(skin);

        let half_w = 0.215 + 0.215 * v.powf(0.85);
        let wrap_depth = 0.095 * (1.0 - v * 0.55);
        let pleat_amp = 0.004 + 0.028 * v;

        for c in 0..=COLS {
            let u = f32::from(c) / f32::from(COLS);
            let s = u * 2.0 - 1.0;
            let x = spine_pt.x + s * half_w;
            let arch_z = s * s * wrap_depth;
            let pleat_z = -(s * 3.5 * PI).cos() * pleat_amp;
            let hem_drop = -(1.0 - s * s) * 0.045 * v;
            let shoulder_lift = (1.0 - v).powi(3) * (s * s) * 0.032;
            grid[usize::from(r) * c_len + usize::from(c)] = Vec3::new(
                x,
                spine_pt.y + hem_drop + shoulder_lift,
                spine_pt.z + arch_z + pleat_z,
            );
        }
    }

    let mut b = SkinBuilder::default();
    for r in 0..r_len {
        let rp = r.saturating_sub(1);
        let rn = (r + 1).min(r_len - 1);
        let v = r as f32 / f32::from(ROWS);
        let skin = row_skins[r];
        for c in 0..c_len {
            let cp = c.saturating_sub(1);
            let cn = (c + 1).min(c_len - 1);
            let u = c as f32 / f32::from(COLS);
            let p = grid[r * c_len + c];
            let dp_du = grid[r * c_len + cn] - grid[r * c_len + cp];
            let dp_dv = grid[rn * c_len + c] - grid[rp * c_len + c];
            let n = dp_du.cross(dp_dv).try_normalize().unwrap_or(Vec3::NEG_Z);
            b.verts.push(Vertex {
                pos: p.to_array(),
                normal: n.to_array(),
                uv: [u, v],
            });
            b.joints.push(skin.0);
            b.weights.push(skin.1);
        }
    }

    let stride = COLS + 1;
    for r in 0..ROWS {
        for c in 0..COLS {
            let i0 = r * stride + c;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            b.indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    b.finish("wayfarer-cloak", mat)
}
