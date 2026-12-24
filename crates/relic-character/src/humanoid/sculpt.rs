//! Anatomical SDF sculpting, expressive multi-part eyes, and fitted garment extraction for
//! [`super::build_humanoid`].

use std::collections::HashMap;

use glam::{Mat4, Quat, Vec3};
use relic_core::color::mix_rgb;
use relic_core::{
    MeshData, Skeleton, SkinnedMesh, SkinningMode, SphereGeometry, StandardMaterial, Vertex,
};

use super::{AnatomyLandmarks, B_HEAD, B_HIPS, B_L_THIGH, B_R_THIGH, B_SPINE, HumanoidBodyParams};
use crate::character::{hex_to_linear, merge_rigid_skinned_parts};
use crate::sdf::{SdfField, SdfPrimitive};

pub(super) fn sculpt_humanoid_sdf(p: &HumanoidBodyParams, lm: &AnatomyLandmarks) -> SdfField {
    let mut f = SdfField::with_capacity(64);
    let s = lm.s;
    let mus = p.musculature.clamp(0.0, 1.0);
    let wt = p.weight.clamp(0.0, 1.0);
    let hd_s = p.head_scale.clamp(0.75, 1.35);
    let jaw_w = p.jaw_width.clamp(0.0, 1.0);
    let k_body = 0.042 * s;
    let k_limb = 0.028 * s;

    // 1. Pelvis, tapered athletic waist, thoracic ribcage, pectorals, lats, and clavicles.
    let pelvis_w = (0.136 + 0.020 * wt + 0.006 * mus) * s;
    let pelvis_d = (0.094 + 0.016 * wt) * s;
    f.add_union(
        SdfPrimitive::ellipsoid(lm.hips, Vec3::new(pelvis_w, 0.098 * s, pelvis_d)),
        k_body,
    );

    let waist_w = (0.112 + 0.024 * wt + 0.008 * mus) * s;
    let waist_d = (0.080 + 0.020 * wt) * s;
    f.add_union(
        SdfPrimitive::ellipsoid(
            lm.spine + Vec3::new(0.0, 0.015 * s, 0.002 * s + 0.008 * wt * s),
            Vec3::new(waist_w, 0.118 * s, waist_d),
        ),
        k_body * 1.1,
    );

    let chest_w = (0.142 + 0.022 * mus + 0.012 * wt) * s * p.shoulder_ratio.powf(0.60);
    let chest_d = (0.098 + 0.014 * mus + 0.012 * wt) * s;
    f.add_union(
        SdfPrimitive::ellipsoid(
            lm.chest + Vec3::new(0.0, 0.024 * s, 0.003 * s),
            Vec3::new(chest_w, 0.135 * s, chest_d),
        ),
        k_body * 1.1,
    );

    for sign in [-1.0_f32, 1.0] {
        let pec_c = lm.chest + Vec3::new(sign * chest_w * 0.42, 0.032 * s, chest_d * 0.68);
        f.add_union(
            SdfPrimitive::oriented_ellipsoid(
                pec_c,
                Vec3::new(
                    chest_w * 0.42,
                    (0.044 + 0.015 * mus) * s,
                    (0.028 + 0.016 * mus + 0.008 * wt) * s,
                ),
                Quat::from_rotation_z(-sign * 0.16),
            ),
            0.028 * s,
        );

        let lat_a = lm.spine + Vec3::new(sign * waist_w * 0.68, 0.02 * s, -0.018 * s);
        let lat_b = Vec3::new(
            sign * (lm.shoulder_x * 0.80),
            lm.shoulder_y - 0.015 * s,
            -0.022 * s,
        );
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lat_a,
                lat_b,
                (0.036 + 0.010 * wt) * s,
                (0.046 + 0.018 * mus) * s,
            ),
            0.032 * s,
        );

        let glute_c = lm.hips + Vec3::new(sign * pelvis_w * 0.44, -0.022 * s, -pelvis_d * 0.60);
        f.add_union(
            SdfPrimitive::ellipsoid(
                glute_c,
                Vec3::new(
                    (0.066 + 0.012 * wt + 0.008 * mus) * s,
                    0.078 * s,
                    (0.050 + 0.014 * mus + 0.010 * wt) * s,
                ),
            ),
            0.032 * s,
        );

        let notch = Vec3::new(sign * 0.020 * s, lm.neck.y - 0.042 * s, chest_d * 0.70);
        let acromion = Vec3::new(
            sign * lm.shoulder_x * 0.94,
            lm.shoulder_y + 0.012 * s,
            0.004 * s,
        );
        f.add_union(SdfPrimitive::capsule(notch, acromion, 0.016 * s), 0.018 * s);
        f.add_union(
            SdfPrimitive::tapered_capsule(
                lm.neck + Vec3::new(sign * 0.026 * s, -0.008 * s, -0.020 * s),
                acromion + Vec3::new(0.0, -0.012 * s, -0.018 * s),
                (0.024 + 0.010 * mus) * s,
                0.022 * s,
            ),
            0.024 * s,
        );
    }

    // 2. Clean Defined Neck & Sculpted Head (cranium, jaw, brow, nose, ears).
    let neck_r = (0.047 + 0.006 * mus + 0.004 * wt) * s;
    f.add_union(
        SdfPrimitive::tapered_capsule(
            lm.chest + Vec3::new(0.0, 0.085 * s, -0.006 * s),
            lm.head + Vec3::new(0.0, 0.030 * s, 0.006 * s),
            neck_r * 1.05,
            neck_r * 0.90,
        ),
        0.024 * s,
    );

    let hc = lm.head + Vec3::new(0.0, 0.084 * s * hd_s, -0.002 * s * hd_s);
    f.add_union(
        SdfPrimitive::ellipsoid(hc, Vec3::new(0.082, 0.104, 0.098) * (s * hd_s)),
        0.024 * s,
    );
    let jaw_rx = (0.052 + 0.016 * jaw_w) * s * hd_s;
    let chin = lm.head + Vec3::new(0.0, -0.002 * s * hd_s, 0.074 * s * hd_s);
    for sign in [-1.0_f32, 1.0] {
        let gonion = lm.head + Vec3::new(sign * jaw_rx, 0.026 * s * hd_s, 0.016 * s * hd_s);
        f.add_union(
            SdfPrimitive::tapered_capsule(gonion, chin, 0.030 * s * hd_s, 0.024 * s * hd_s),
            0.022 * s * hd_s,
        );
        let brow_a = Vec3::new(
            0.0,
            lm.eye_l.y + 0.016 * s * hd_s,
            lm.eye_l.z + 0.010 * s * hd_s,
        );
        let brow_b = Vec3::new(
            sign * 0.054 * s * hd_s,
            lm.eye_l.y + 0.013 * s * hd_s,
            lm.eye_l.z - 0.006 * s * hd_s,
        );
        f.add_union(
            SdfPrimitive::capsule(brow_a, brow_b, 0.014 * s * hd_s),
            0.014 * s * hd_s,
        );
        let ear_pos = hc
            + Vec3::new(
                sign * 0.078 * s * hd_s,
                -0.010 * s * hd_s,
                -0.004 * s * hd_s,
            );
        f.add_union(
            SdfPrimitive::oriented_ellipsoid(
                ear_pos,
                Vec3::new(0.015, 0.026, 0.018) * (s * hd_s),
                Quat::from_rotation_y(sign * 0.25),
            ),
            0.010 * s * hd_s,
        );
    }
    let nose_top = Vec3::new(
        0.0,
        lm.eye_l.y + 0.010 * s * hd_s,
        lm.eye_l.z + 0.008 * s * hd_s,
    );
    let nose_tip = Vec3::new(
        0.0,
        lm.eye_l.y - 0.024 * s * hd_s,
        lm.eye_l.z + 0.026 * s * hd_s,
    );
    f.add_union(
        SdfPrimitive::tapered_capsule(nose_top, nose_tip, 0.014 * s * hd_s, 0.016 * s * hd_s),
        0.012 * s * hd_s,
    );

    // 3. Bilateral Arms (proportional deltoids, biceps, forearms, palms).
    for (sign, elbow, wrist, hand_tip) in [
        (-1.0_f32, lm.l_elbow, lm.l_wrist, lm.l_hand_tip),
        (1.0_f32, lm.r_elbow, lm.r_wrist, lm.r_hand_tip),
    ] {
        let sh = Vec3::new(sign * lm.shoulder_x, lm.shoulder_y, -0.008 * s);
        let delt_r = (0.046 + 0.013 * mus + 0.005 * wt) * s;
        f.add_controlled_union(
            SdfPrimitive::ellipsoid(
                sh.lerp(elbow, 0.18) + Vec3::new(sign * 0.004 * s, 0.002 * s, 0.0),
                Vec3::new(delt_r, delt_r * 1.15, delt_r * 0.94),
            ),
            k_limb,
            0.88,
        );

        let arm_r_top = (0.043 + 0.012 * mus + 0.006 * wt) * s;
        let arm_r_bot = (0.036 + 0.007 * mus + 0.004 * wt) * s;
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(sh, elbow, arm_r_top, arm_r_bot),
            k_limb,
            0.90,
        );
        let bicep_c = sh.lerp(elbow, 0.50) + Vec3::new(0.0, 0.0, 0.012 * (0.3 + mus) * s);
        f.add_controlled_union(
            SdfPrimitive::capsule(sh.lerp(elbow, 0.30), bicep_c, (0.038 + 0.018 * mus) * s),
            0.022 * s,
            0.90,
        );

        let fore_belly = elbow.lerp(wrist, 0.28);
        let fore_r_max = (0.043 + 0.013 * mus + 0.005 * wt) * s;
        let wrist_r = (0.028 + 0.003 * mus) * s;
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(elbow, fore_belly, arm_r_bot * 0.96, fore_r_max),
            0.020 * s,
            0.92,
        );
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(fore_belly, wrist, fore_r_max, wrist_r),
            0.018 * s,
            0.92,
        );

        let palm_c = wrist.lerp(hand_tip, 0.48);
        let hand_dir = (hand_tip - wrist).normalize_or(Vec3::NEG_Y);
        f.add_controlled_union(
            SdfPrimitive::oriented_ellipsoid(
                palm_c,
                Vec3::new(0.023 * s, 0.060 * s, 0.040 * s),
                Quat::from_rotation_arc(Vec3::NEG_Y, hand_dir),
            ),
            0.016 * s,
            0.95,
        );
        let thumb_tip = wrist.lerp(hand_tip, 0.52) + Vec3::new(0.0, 0.0, 0.042 * s);
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(
                wrist.lerp(hand_tip, 0.20) + Vec3::new(0.0, 0.0, 0.018 * s),
                thumb_tip,
                0.017 * s,
                0.015 * s,
            ),
            0.012 * s,
            0.95,
        );
    }

    // 4. Bilateral Legs (quads, gastrocnemius calves, ankles, sculpted feet).
    for sign in [-1.0_f32, 1.0] {
        let hip = Vec3::new(sign * lm.hip_x, lm.hip_y, 0.0);
        let knee = Vec3::new(sign * lm.knee_x, lm.knee_y, 0.014 * s);
        let ankle = Vec3::new(sign * lm.ankle_x, lm.ankle_y, -0.010 * s);

        let thigh_top = (0.080 + 0.016 * mus + 0.016 * wt) * s;
        let knee_r = (0.054 + 0.007 * mus + 0.005 * wt) * s;
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(hip, knee, thigh_top, knee_r),
            k_limb * 1.15,
            0.96,
        );

        let quad_a = hip.lerp(knee, 0.22) + Vec3::new(sign * 0.012 * s, 0.0, 0.018 * s);
        let quad_b = hip.lerp(knee, 0.72) + Vec3::new(sign * 0.006 * s, 0.0, 0.020 * s);
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(
                quad_a,
                quad_b,
                (0.058 + 0.020 * mus) * s,
                (0.044 + 0.014 * mus) * s,
            ),
            0.024 * s,
            0.96,
        );

        let calf_belly = knee.lerp(ankle, 0.32) + Vec3::new(sign * 0.003 * s, 0.0, -0.014 * s);
        let calf_r = (0.056 + 0.016 * mus + 0.008 * wt) * s;
        let ankle_r = (0.036 + 0.003 * mus) * s;
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(knee, calf_belly, knee_r * 0.96, calf_r),
            0.022 * s,
            0.95,
        );
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(calf_belly, ankle, calf_r, ankle_r),
            0.020 * s,
            0.95,
        );

        let heel = Vec3::new(sign * lm.ankle_x, 0.034 * s, -0.048 * s);
        let ball = Vec3::new(sign * lm.ankle_x, 0.026 * s, 0.102 * s);
        let toes = Vec3::new(sign * lm.ankle_x, 0.022 * s, 0.145 * s);
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(ankle, ball, ankle_r * 0.95, 0.034 * s),
            0.020 * s,
            0.95,
        );
        f.add_controlled_union(
            SdfPrimitive::tapered_capsule(heel, ball, 0.034 * s, 0.040 * s),
            0.018 * s,
            0.95,
        );
        f.add_controlled_union(
            SdfPrimitive::ellipsoid(toes, Vec3::new(0.044 * s, 0.022 * s, 0.036 * s)),
            0.016 * s,
            0.95,
        );
    }

    // 5. Subtractive anatomical cavities (eye sockets, sternal linea alba, lumbar groove).
    for eye in [lm.eye_l, lm.eye_r] {
        f.add_subtract(
            SdfPrimitive::ellipsoid(
                eye + Vec3::new(0.0, 0.0, 0.005 * s * hd_s),
                Vec3::new(1.22, 0.95, 0.95) * lm.eye_radius,
            ),
            0.008 * s * hd_s,
        );
    }
    if mus > 0.25 {
        let groove_depth = 0.010 * mus * s;
        f.add_subtract(
            SdfPrimitive::capsule(
                lm.spine + Vec3::new(0.0, -0.02 * s, waist_d + 0.012 * s),
                lm.chest + Vec3::new(0.0, 0.09 * s, chest_d + 0.014 * s),
                groove_depth + 0.008 * s,
            ),
            0.018 * s,
        );
        f.add_subtract(
            SdfPrimitive::capsule(
                lm.hips + Vec3::new(0.0, 0.04 * s, -pelvis_d - 0.008 * s),
                lm.chest + Vec3::new(0.0, 0.10 * s, -chest_d - 0.008 * s),
                groove_depth + 0.010 * s,
            ),
            0.020 * s,
        );
    }

    f
}

pub(super) fn build_eye_accents(
    params: &HumanoidBodyParams,
    lm: &AnatomyLandmarks,
    skeleton: &Skeleton,
) -> Vec<SkinnedMesh> {
    let r = lm.eye_radius;
    let sphere = SphereGeometry::new(1.0, 18).to_mesh_data();
    let head_bone = B_HEAD as u16;

    let mut sclera_mat = StandardMaterial::from_hex(0xf4f1ec).with_roughness(0.12);
    sclera_mat.clearcoat = 0.95;
    sclera_mat.clearcoat_roughness = 0.05;

    let mut iris_mat = StandardMaterial::from_hex(params.eye_hex)
        .with_roughness(0.18)
        .with_emissive(0.18);
    iris_mat.clearcoat = 0.95;
    iris_mat.clearcoat_roughness = 0.05;

    let pupil_mat = StandardMaterial::from_hex(0x090b10).with_roughness(0.08);

    let mut sclera_parts = Vec::with_capacity(2);
    let mut iris_parts = Vec::with_capacity(2);
    let mut pupil_parts = Vec::with_capacity(2);

    for eye in [lm.eye_l, lm.eye_r] {
        sclera_parts.push((
            sphere.clone(),
            head_bone,
            Mat4::from_scale_rotation_translation(Vec3::splat(r), Quat::IDENTITY, eye),
        ));
        iris_parts.push((
            sphere.clone(),
            head_bone,
            Mat4::from_scale_rotation_translation(
                Vec3::new(r * 0.54, r * 0.54, r * 0.25),
                Quat::IDENTITY,
                eye + Vec3::new(0.0, 0.0, r * 0.84),
            ),
        ));
        pupil_parts.push((
            sphere.clone(),
            head_bone,
            Mat4::from_scale_rotation_translation(
                Vec3::new(r * 0.26, r * 0.26, r * 0.16),
                Quat::IDENTITY,
                eye + Vec3::new(0.0, 0.0, r * 0.96),
            ),
        ));
    }

    let mut out = Vec::with_capacity(3);
    if let Some(m) = merge_rigid_skinned_parts(
        "humanoid_sclera",
        &sclera_parts,
        skeleton.clone(),
        sclera_mat,
    ) {
        out.push(m);
    }
    if let Some(m) =
        merge_rigid_skinned_parts("humanoid_iris", &iris_parts, skeleton.clone(), iris_mat)
    {
        out.push(m);
    }
    if let Some(m) =
        merge_rigid_skinned_parts("humanoid_pupil", &pupil_parts, skeleton.clone(), pupil_mat)
    {
        out.push(m);
    }
    out
}

pub(super) fn build_fitted_garment(
    body_mesh: &MeshData,
    body_joints: &[[u16; 4]],
    body_weights: &[[f32; 4]],
    lm: &AnatomyLandmarks,
    garment_hex: u32,
    skeleton: Skeleton,
) -> Option<SkinnedMesh> {
    let s = lm.s;
    let y_hi = lm.hips.y + 0.075 * s;
    let y_lo = lm.knee_y + (lm.hip_y - lm.knee_y) * 0.56;
    let offset = 0.0032 * s;

    let mut remap: HashMap<u16, u16> = HashMap::new();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let mut joints: Vec<[u16; 4]> = Vec::new();
    let mut weights: Vec<[f32; 4]> = Vec::new();

    for tri in body_mesh.indices.as_chunks::<3>().0 {
        let [i0, i1, i2] = *tri;
        let cy = (body_mesh.vertices[i0 as usize].pos[1]
            + body_mesh.vertices[i1 as usize].pos[1]
            + body_mesh.vertices[i2 as usize].pos[1])
            / 3.0;
        let cx = ((body_mesh.vertices[i0 as usize].pos[0]
            + body_mesh.vertices[i1 as usize].pos[0]
            + body_mesh.vertices[i2 as usize].pos[0])
            / 3.0)
            .abs();
        if cy < y_lo - 0.018 * cx || cy > y_hi + 0.014 * cx {
            continue;
        }
        let valid_pelvis_leg = [i0, i1, i2].into_iter().all(|vi| {
            let jb = usize::from(body_joints[vi as usize][0]);
            matches!(jb, B_HIPS | B_SPINE | B_L_THIGH | B_R_THIGH)
        });
        if !valid_pelvis_leg {
            continue;
        }

        let mut mapped = [0_u16; 3];
        for (slot, src) in mapped.iter_mut().zip([i0, i1, i2]) {
            if let Some(&existing) = remap.get(&src) {
                *slot = existing;
            } else {
                let dst = u16::try_from(vertices.len()).ok()?;
                let sv = body_mesh.vertices[src as usize];
                let p = Vec3::from_array(sv.pos) + Vec3::from_array(sv.normal) * offset;
                vertices.push(Vertex::new(p.to_array(), sv.normal, sv.uv));
                joints.push(body_joints[src as usize]);
                weights.push(body_weights[src as usize]);
                remap.insert(src, dst);
                *slot = dst;
            }
        }
        indices.extend_from_slice(&mapped);
    }

    if indices.is_empty() {
        return None;
    }

    // Snap boundary hem & waistband vertices onto clean tailored contour lines (`0` sawtooth edges).
    let mut edge_counts: HashMap<(u16, u16), u8> = HashMap::with_capacity(indices.len());
    for tri in indices.as_chunks::<3>().0 {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    for ((a, b), count) in edge_counts {
        if count == 1 {
            for vi in [a as usize, b as usize] {
                let x_abs = vertices[vi].pos[0].abs();
                let hem = y_lo - 0.018 * x_abs;
                let waist = y_hi + 0.014 * x_abs;
                if (vertices[vi].pos[1] - hem).abs() < 0.035 * s {
                    vertices[vi].pos[1] = hem;
                } else if (vertices[vi].pos[1] - waist).abs() < 0.035 * s {
                    vertices[vi].pos[1] = waist;
                }
            }
        }
    }

    let gar_lin = hex_to_linear(garment_hex);
    let mut mat = StandardMaterial::from_hex(garment_hex)
        .with_roughness(0.68)
        .with_metallic(0.04)
        .with_double_sided(true);
    mat.sheen = 0.55;
    mat.sheen_roughness = 0.42;
    mat.sheen_color = mix_rgb(gar_lin, [1.0, 1.0, 1.0], 0.35);

    Some(
        SkinnedMesh::new(
            MeshData::new(vertices, indices),
            joints,
            weights,
            skeleton,
            mat,
        )
        .with_name("humanoid_garment")
        .with_skinning_mode(SkinningMode::DualQuaternion),
    )
}
