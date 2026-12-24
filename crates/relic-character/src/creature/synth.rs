//! Procedural rig, SDF sculpting, Surface Nets extraction, and Geodesic Voxel Binding for
//! [`super::CreatureBlueprint`].

use glam::{FloatExt, Mat4, Quat, Vec3};
use relic_anim::{Rig, Side};
use relic_core::{SkinnedMesh, SkinningMode, SphereGeometry, StandardMaterial, Transform};

use super::CreatureBlueprint;
use crate::character::{
    GeneratedCharacter, LimbChain, SurfaceMaps, merge_rigid_skinned_parts,
    standalone_skeleton_for_rig,
};
use crate::sdf::{SdfField, SdfPrimitive};
use crate::skin_weights::{BoneSegment, GeodesicBindConfig, compute_geodesic_skin_weights};
use crate::surface_nets::{SurfaceNetsConfig, extract_surface_nets};

/// Synthesizes a complete procedural [`GeneratedCharacter`] from `bp`.
pub fn build_creature(bp: &CreatureBlueprint) -> GeneratedCharacter {
    let s = bp.scale.clamp(0.40, 2.50);
    let bulk = bp.bulk.clamp(0.0, 1.0);
    let pairs = bp.leg_pairs.clamp(1, 4) as usize;
    let is_arthropod = pairs >= 3;
    let is_upright = bp.spine_pitch > 0.75;

    let upper_l = bp.upper_leg_length * s;
    let lower_l = bp.lower_leg_length * s;
    let splay = bp.leg_splay.clamp(0.0, 1.20);
    let foot_h = (0.048 + 0.015 * bulk) * s;

    let stand_hip_y = if is_arthropod {
        foot_h + (upper_l + lower_l) * (0.50 - 0.08 * splay).clamp(0.32, 0.56)
    } else {
        foot_h + (upper_l + lower_l) * 0.80
    };

    let spine_len = bp.spine_length * s;
    let pitch = bp.spine_pitch;
    let spine_dir = Vec3::new(0.0, pitch.sin(), pitch.cos()).normalize_or(Vec3::Z);
    let spine_up = Vec3::new(0.0, pitch.cos(), -pitch.sin()).normalize_or(Vec3::Y);

    let pelvis_z = if is_upright {
        -0.04 * s
    } else {
        -0.46 * spine_len
    };
    let pelvis_pos = Vec3::new(0.0, stand_hip_y, pelvis_z);
    let spine_point = |t: f32| -> Vec3 {
        let arch = (std::f32::consts::PI * t).sin() * (bp.spine_arch * s);
        pelvis_pos + spine_dir * (spine_len * t) + spine_up * arch
    };

    let mut rb = Rig::builder();
    let mut segs: Vec<BoneSegment> = Vec::with_capacity(48);
    let mut sdf = SdfField::with_capacity(80);

    let p0 = spine_point(0.0);
    let p1 = spine_point(0.34);
    let p2 = spine_point(0.68);
    let p3 = spine_point(1.0);

    let b_pelvis = rb.add_root("pelvis", Transform::from_translation(p0));
    let b_spine1 = rb.add_bone("spine_1", b_pelvis, Transform::from_translation(p1 - p0));
    let b_spine2 = rb.add_bone("spine_2", b_spine1, Transform::from_translation(p2 - p1));
    let b_chest = rb.add_bone("chest", b_spine2, Transform::from_translation(p3 - p2));
    let spine_bones = [b_pelvis, b_spine1, b_spine2, b_chest];
    let spine_pts = [p0, p1, p2, p3];

    segs.push(BoneSegment::new(b_pelvis as u16, p0, p0.lerp(p1, 0.85)));
    segs.push(BoneSegment::new(b_spine1 as u16, p1, p1.lerp(p2, 0.85)));
    segs.push(BoneSegment::new(b_spine2 as u16, p2, p2.lerp(p3, 0.85)));
    segs.push(BoneSegment::new(b_chest as u16, p2.lerp(p3, 0.65), p3));

    let r_pelvis = (0.125 + 0.045 * bulk) * s;
    let r_waist = (0.102 + 0.040 * bulk) * s;
    let r_chest = (0.148 + 0.062 * bulk) * s;
    let k_torso = 0.055 * s;

    sdf.add_union(
        SdfPrimitive::tapered_capsule(p0, p1, r_pelvis, r_waist),
        k_torso,
    );
    sdf.add_union(
        SdfPrimitive::tapered_capsule(p1, p3, r_waist, r_chest),
        k_torso * 1.1,
    );
    let chest_radii = if is_arthropod {
        // Wide, sleek dorsal carapace shield rather than a deep hanging keel.
        Vec3::new(r_chest * 1.24, r_chest * 0.72, r_chest * 1.15)
    } else if is_upright {
        Vec3::new(r_chest * 1.10, r_chest * 1.08, r_chest * 0.92)
    } else {
        // Athletic lupine/quadruped deep narrow ribcage keel.
        Vec3::new(r_chest * 0.80, r_chest * 1.08, r_chest * 1.14)
    };
    let chest_offset = if is_arthropod {
        spine_up * (0.015 * s)
    } else {
        -spine_up * (0.022 * s)
    };
    sdf.add_union(
        SdfPrimitive::ellipsoid(p2.lerp(p3, 0.60) + chest_offset, chest_radii),
        k_torso,
    );
    if is_arthropod {
        let abd_c = p0 - spine_dir * (0.24 * s) + Vec3::Y * (0.04 * s);
        sdf.add_union(
            SdfPrimitive::oriented_ellipsoid(
                abd_c,
                Vec3::new(r_pelvis * 1.18, r_pelvis * 1.02, 0.24 * s),
                Quat::from_rotation_x(0.16),
            ),
            0.045 * s,
        );
    }

    if bp.dorsal_ridge > 0.05 {
        let ridge_count = 6;
        for i in 0..ridge_count {
            let t = 0.12 + 0.78 * (i as f32) / ((ridge_count - 1) as f32);
            let base = spine_point(t) + spine_up * (r_waist.lerp(r_chest, t) * 0.86);
            let h_fin =
                (0.045 + 0.075 * bp.dorsal_ridge) * s * (1.0 - (2.0 * t - 1.0).powi(2) * 0.45);
            let tip_dir = (spine_up * 0.82 - spine_dir * 0.57).normalize_or(Vec3::Y);
            sdf.add_union(
                SdfPrimitive::tapered_capsule(
                    base,
                    base + tip_dir * h_fin,
                    0.028 * s * (0.65 + 0.55 * bp.dorsal_ridge),
                    0.016 * s,
                ),
                0.020 * s,
            );
        }
    }

    // Neck, Head, Snout, Jaw, Ears, and Curved Horns.
    let neck_dir = if is_upright {
        Vec3::new(0.0, 0.96, 0.28).normalize()
    } else if is_arthropod {
        Vec3::new(0.0, 0.18, 0.98).normalize()
    } else {
        Vec3::new(0.0, 0.66, 0.75).normalize()
    };
    let neck_base = p3 + spine_up * (0.02 * s);
    let head_pos = neck_base + neck_dir * (bp.neck_length * s);
    let head_r = bp.head_size * s * (0.92 + 0.16 * bulk);

    let b_neck = rb.add_bone("neck", b_chest, Transform::from_translation(neck_base - p3));
    let b_head = rb.add_bone(
        "head",
        b_neck,
        Transform::from_translation(head_pos - neck_base),
    );
    let jaw_pos = head_pos + Vec3::new(0.0, -head_r * 0.42, head_r * 0.36);
    let b_jaw = rb.add_bone(
        "jaw",
        b_head,
        Transform::from_translation(jaw_pos - head_pos),
    );
    let head_bones = vec![b_spine2, b_chest, b_neck, b_head];

    segs.push(BoneSegment::new(b_neck as u16, neck_base, head_pos));
    segs.push(BoneSegment::new(
        b_head as u16,
        head_pos,
        head_pos
            + Vec3::new(
                0.0,
                head_r * 0.35,
                bp.snout_length * s * 0.85 + head_r * 0.5,
            ),
    ));
    segs.push(BoneSegment::new(
        b_jaw as u16,
        jaw_pos,
        jaw_pos + Vec3::new(0.0, -0.02 * s, (bp.snout_length * s * 0.75).max(0.05 * s)),
    ));

    sdf.add_union(
        SdfPrimitive::tapered_capsule(neck_base, head_pos, r_chest * 0.62, head_r * 0.80),
        0.042 * s,
    );
    sdf.add_union(
        SdfPrimitive::ellipsoid(
            head_pos + Vec3::new(0.0, head_r * 0.12, head_r * 0.14),
            Vec3::new(head_r * 0.94, head_r * 0.88, head_r * 1.08),
        ),
        0.032 * s,
    );

    if bp.snout_length > 0.01 {
        let snout_tip =
            head_pos + Vec3::new(0.0, -head_r * 0.06, head_r * 0.65 + bp.snout_length * s);
        sdf.add_union(
            SdfPrimitive::tapered_capsule(
                head_pos + Vec3::new(0.0, 0.0, head_r * 0.25),
                snout_tip,
                head_r * 0.64,
                (head_r * 0.34).max(0.018 * s),
            ),
            0.026 * s,
        );
        let jaw_tip = jaw_pos + Vec3::new(0.0, -head_r * 0.08, bp.snout_length * s * 0.78);
        let jaw_r = head_r * (0.26 + 0.20 * bp.jaw_size);
        sdf.add_union(
            SdfPrimitive::tapered_capsule(
                jaw_pos,
                jaw_tip,
                jaw_r * 1.15,
                (jaw_r * 0.68).max(0.016 * s),
            ),
            0.022 * s,
        );
    }

    let mut eye_positions = Vec::with_capacity(4);
    let eye_r = (head_r * 0.18).max(0.014 * s);
    for sign in [-1.0_f32, 1.0] {
        let eye_p = head_pos + Vec3::new(sign * head_r * 0.68, head_r * 0.24, head_r * 0.66);
        eye_positions.push((eye_p, eye_r));
        if is_arthropod {
            eye_positions.push((
                eye_p + Vec3::new(sign * eye_r * 0.85, eye_r * 0.55, -eye_r * 0.55),
                eye_r * 0.68,
            ));
        }

        if bp.ear_length > 0.01 {
            let ear_base =
                head_pos + Vec3::new(sign * head_r * 0.62, head_r * 0.66, -head_r * 0.10);
            let ear_dir = Vec3::new(sign * 0.42, 0.88, -0.20).normalize();
            sdf.add_union(
                SdfPrimitive::horn_arc(
                    ear_base,
                    ear_dir,
                    Vec3::new(0.0, 0.2, 1.0),
                    bp.ear_length * s,
                    1.2 / s,
                    (head_r * 0.30).max(0.024 * s),
                    (head_r * 0.13).max(0.016 * s),
                ),
                0.018 * s,
            );
        }

        if bp.horn_length > 0.01 {
            let (horn_base, horn_dir, horn_bend) = if is_arthropod {
                let base =
                    head_pos + Vec3::new(sign * head_r * 0.56, -head_r * 0.18, head_r * 0.72);
                let dir =
                    Vec3::new(sign * bp.horn_splay.sin(), -0.14, bp.horn_splay.cos()).normalize();
                let bend = Vec3::new(-sign * 0.95, 0.15, -0.25).normalize();
                (base, dir, bend)
            } else {
                let base = head_pos + Vec3::new(sign * head_r * 0.62, head_r * 0.62, head_r * 0.04);
                let dir = Vec3::new(
                    sign * bp.horn_splay.sin(),
                    0.58,
                    -0.25 * bp.horn_splay.cos(),
                )
                .normalize();
                let bend = Vec3::new(-sign * 0.35, 0.62, 0.70).normalize();
                (base, dir, bend)
            };
            sdf.add_union(
                SdfPrimitive::horn_arc(
                    horn_base,
                    horn_dir,
                    horn_bend,
                    bp.horn_length * s,
                    bp.horn_curvature / s,
                    (head_r * 0.36).max(0.032 * s),
                    (head_r * 0.13).max(0.017 * s),
                ),
                0.022 * s,
            );
        }
    }

    if bp.has_arms {
        let arm_attach = spine_point(0.86);
        let sh_x = r_chest * 1.18;
        let arm_u = 0.31 * s;
        let arm_l = 0.29 * s;
        for (side_tag, sign) in [("l", -1.0_f32), ("r", 1.0_f32)] {
            let sh = arm_attach + Vec3::new(sign * sh_x, 0.02 * s, 0.0);
            let el = sh + Vec3::new(sign * 0.16 * s, -arm_u * 0.88, -0.04 * s);
            let wr = el + Vec3::new(sign * 0.10 * s, -arm_l * 0.84, 0.12 * s);
            let claw = wr + Vec3::new(sign * 0.03 * s, -0.09 * s, 0.07 * s);

            let b_sh = rb.add_bone(
                format!("{side_tag}_arm_upper"),
                b_chest,
                Transform::from_translation(sh - p3),
            );
            let b_el = rb.add_bone(
                format!("{side_tag}_arm_fore"),
                b_sh,
                Transform::from_translation(el - sh),
            );
            let b_wr = rb.add_bone(
                format!("{side_tag}_arm_hand"),
                b_el,
                Transform::from_translation(wr - el),
            );
            segs.push(BoneSegment::new(b_sh as u16, sh, sh.lerp(el, 0.94)));
            segs.push(BoneSegment::new(b_el as u16, el, el.lerp(wr, 0.94)));
            segs.push(BoneSegment::new(b_wr as u16, wr, claw));

            let r_sh = (0.062 + 0.024 * bulk) * s;
            let r_el = (0.048 + 0.016 * bulk) * s;
            let r_wr = (0.038 + 0.010 * bulk) * s;
            sdf.add_controlled_union(
                SdfPrimitive::ellipsoid(sh, Vec3::splat(r_sh * 1.15)),
                0.035 * s,
                0.85,
            );
            sdf.add_controlled_union(
                SdfPrimitive::tapered_capsule(sh, el, r_sh, r_el),
                0.030 * s,
                0.92,
            );
            sdf.add_controlled_union(
                SdfPrimitive::tapered_capsule(el, wr, r_el * 1.06, r_wr),
                0.024 * s,
                0.92,
            );
            sdf.add_controlled_union(
                SdfPrimitive::tapered_capsule(wr, claw, r_wr * 1.08, 0.024 * s),
                0.020 * s,
                0.94,
            );
        }
    }

    // Articulated Multi-Segment Tail.
    let mut tail_bones = Vec::new();
    let tail_n = bp.tail_segments.min(6) as usize;
    if tail_n > 0 && bp.tail_length > 0.04 {
        let seg_len = (bp.tail_length * s) / (tail_n as f32);
        let mut parent_b = b_pelvis;
        let mut parent_p = p0;
        let mut cur_p = p0 - spine_dir * (r_pelvis * 0.68) + Vec3::Y * (0.02 * s);

        for ti in 0..tail_n {
            let frac = (ti as f32) / (tail_n as f32);
            let dir = if is_arthropod {
                let angle = 0.25 + frac * 1.05;
                Vec3::new(0.0, angle.sin(), -angle.cos()).normalize()
            } else {
                Vec3::new(0.0, -0.28 + frac * 0.36, -1.0).normalize()
            };
            let next_p = cur_p + dir * seg_len;
            let tb = rb.add_bone(
                format!("tail_{ti}"),
                parent_b,
                Transform::from_translation(cur_p - parent_p),
            );
            tail_bones.push(tb);
            segs.push(BoneSegment::new(tb as u16, cur_p, next_p));

            let r_a = ((0.056 + 0.018 * bulk) * s * (1.0 - 0.62 * frac)).max(0.018 * s);
            let r_b =
                ((0.056 + 0.018 * bulk) * s * (1.0 - 0.62 * ((ti + 1) as f32 / tail_n as f32)))
                    .max(0.017 * s);
            sdf.add_controlled_union(
                SdfPrimitive::tapered_capsule(cur_p, next_p, r_a, r_b),
                0.028 * s,
                0.88,
            );
            parent_b = tb;
            parent_p = cur_p;
            cur_p = next_p;
        }
        let tip_b = rb.add_bone(
            "tail_tip",
            parent_b,
            Transform::from_translation(cur_p - parent_p),
        );
        tail_bones.push(tip_b);
    }

    // Bilateral Walking Leg Pairs.
    let mut limbs = Vec::with_capacity(pairs * 2);
    for pair_idx in 0..pairs {
        let spine_t = if pairs == 1 {
            0.0
        } else {
            let u = 1.0 - (pair_idx as f32) / ((pairs - 1) as f32);
            0.04 + 0.88 * u
        };
        let anchor_idx = if spine_t > 0.78 {
            3
        } else if spine_t > 0.50 {
            2
        } else if spine_t > 0.22 {
            1
        } else {
            0
        };
        let parent_bone = spine_bones[anchor_idx];
        let parent_pos = spine_pts[anchor_idx];
        let spine_at_t = spine_point(spine_t);
        let body_r_here = r_pelvis.lerp(r_chest, spine_t);
        let bend = bp.bend_polarity[pair_idx.min(3)];

        for (side, side_tag, sign) in [(Side::Left, "l", -1.0_f32), (Side::Right, "r", 1.0_f32)] {
            let hip_x = body_r_here * (0.74 + 0.16 * splay);
            let hip_y = spine_at_t.y - body_r_here * if is_arthropod { 0.22 } else { 0.30 };
            let hip_pos = Vec3::new(sign * hip_x, hip_y, spine_at_t.z);

            let (knee_pos, foot_pos, lateral_pole) = if is_arthropod {
                let foot_x = hip_x + (upper_l + lower_l) * (0.34 + 0.32 * splay);
                let fan_z = bend * 0.22 * (upper_l + lower_l);
                let foot = Vec3::new(sign * foot_x, foot_h * 0.55, hip_pos.z + fan_z);
                let knee = Vec3::new(
                    sign * (hip_x + upper_l * (0.66 + 0.22 * splay)),
                    hip_pos.y + upper_l * (0.32 + 0.14 * splay),
                    hip_pos.z + fan_z * 0.48,
                );
                (knee, foot, 0.85)
            } else {
                let foot_x = hip_x + (0.04 + 0.18 * splay) * s;
                let foot_z = hip_pos.z + (-bend * 0.04 * s);
                let foot = Vec3::new(sign * foot_x, foot_h, foot_z);
                let mid_y = foot.y.lerp(hip_pos.y, 0.51);
                let knee_z = hip_pos.z.lerp(foot_z, 0.5) + bend * (0.11 * (upper_l + lower_l));
                let knee = Vec3::new(sign * hip_x.lerp(foot_x, 0.55), mid_y, knee_z);
                (knee, foot, 0.12 * splay)
            };

            let b_hip = rb.add_bone(
                format!("leg_{pair_idx}_{side_tag}_hip"),
                parent_bone,
                Transform::from_translation(hip_pos - parent_pos),
            );
            let b_knee = rb.add_bone(
                format!("leg_{pair_idx}_{side_tag}_knee"),
                b_hip,
                Transform::from_translation(knee_pos - hip_pos),
            );
            let b_foot = rb.add_bone(
                format!("leg_{pair_idx}_{side_tag}_foot"),
                b_knee,
                Transform::from_translation(foot_pos - knee_pos),
            );

            segs.push(BoneSegment::new(
                b_hip as u16,
                hip_pos,
                hip_pos.lerp(knee_pos, 0.94),
            ));
            segs.push(BoneSegment::new(
                b_knee as u16,
                knee_pos,
                knee_pos.lerp(foot_pos, 0.94),
            ));
            let paw_tip = if is_arthropod {
                foot_pos + Vec3::new(sign * 0.02 * s, -foot_pos.y, 0.0)
            } else {
                Vec3::new(foot_pos.x, 0.022 * s, foot_pos.z + 0.095 * s)
            };
            segs.push(BoneSegment::new(b_foot as u16, foot_pos, paw_tip));

            let r_hip = if is_arthropod {
                (0.052 + 0.018 * bulk) * s
            } else {
                (0.078 + 0.032 * bulk) * s
            };
            let r_knee = if is_arthropod {
                (0.036 + 0.010 * bulk) * s
            } else {
                (0.048 + 0.014 * bulk) * s
            };
            let r_ankle = if is_arthropod {
                0.021 * s
            } else {
                (0.034 + 0.008 * bulk) * s
            };

            if !is_arthropod {
                sdf.add_controlled_union(
                    SdfPrimitive::ellipsoid(
                        hip_pos.lerp(knee_pos, 0.22),
                        Vec3::new(r_hip * 0.92, r_hip * 1.18, r_hip * 1.15),
                    ),
                    0.038 * s,
                    0.92,
                );
            }
            sdf.add_controlled_union(
                SdfPrimitive::tapered_capsule(hip_pos, knee_pos, r_hip, r_knee),
                0.032 * s,
                0.95,
            );
            sdf.add_controlled_union(
                SdfPrimitive::tapered_capsule(knee_pos, foot_pos, r_knee * 1.04, r_ankle),
                0.022 * s,
                0.96,
            );
            if is_arthropod {
                sdf.add_controlled_union(
                    SdfPrimitive::tapered_capsule(foot_pos, paw_tip, r_ankle, 0.016 * s),
                    0.016 * s,
                    0.96,
                );
            } else {
                let heel = Vec3::new(foot_pos.x, 0.026 * s, foot_pos.z - 0.025 * s);
                sdf.add_controlled_union(
                    SdfPrimitive::tapered_capsule(heel, paw_tip, r_ankle * 1.05, r_ankle * 1.12),
                    0.020 * s,
                    0.96,
                );
            }

            limbs.push(LimbChain {
                hip_bone: b_hip,
                knee_bone: b_knee,
                foot_bone: b_foot,
                toe_bone: None,
                side,
                pair_index: pair_idx as u8,
                bend_sign: if bend.abs() < 0.05 {
                    1.0
                } else {
                    bend.signum()
                },
                lateral_pole,
                rest_foot_offset: Vec3::new(foot_pos.x, 0.0, foot_pos.z),
                foot_height: foot_pos.y.max(0.015 * s),
            });
        }
    }

    let rig = rb
        .build()
        .unwrap_or_else(|_| relic_anim::HumanoidRig::standard_rig());
    let skeleton = standalone_skeleton_for_rig(&rig);

    let target_voxel = bp
        .voxel_size
        .unwrap_or_else(|| (0.0225 * s).clamp(0.015, 0.035));
    let extracted = extract_surface_nets(
        &sdf,
        &SurfaceNetsConfig::new()
            .with_voxel_size(target_voxel)
            .with_smoothing_iterations(3)
            .with_iso_projection(0.46),
    );

    let binding = compute_geodesic_skin_weights(
        &extracted.grid,
        &extracted.mesh.vertices,
        &extracted.vertex_cells,
        &segs,
        &GeodesicBindConfig::new()
            .with_falloff_sigma(0.028 * s)
            .with_min_weight(0.012),
    );

    let body_mat = bp
        .material_preset
        .build_material(bp.body_hex, bp.accent_hex);
    let body_mesh = SkinnedMesh::new(
        extracted.mesh,
        binding.joints,
        binding.weights,
        skeleton.clone(),
        body_mat,
    )
    .with_name("creature_body")
    .with_skinning_mode(SkinningMode::DualQuaternion);

    let sphere = SphereGeometry::new(1.0, 16).to_mesh_data();
    let head_u16 = b_head as u16;
    let mut eye_parts = Vec::with_capacity(eye_positions.len());
    let mut pupil_parts = Vec::with_capacity(eye_positions.len());
    for &(ep, er) in &eye_positions {
        eye_parts.push((
            sphere.clone(),
            head_u16,
            Mat4::from_scale_rotation_translation(Vec3::splat(er), Quat::IDENTITY, ep),
        ));
        let out_dir = Vec3::new(ep.x.signum() * 0.45, 0.08, 0.88).normalize();
        pupil_parts.push((
            sphere.clone(),
            head_u16,
            Mat4::from_scale_rotation_translation(
                Vec3::splat(er * 0.46),
                Quat::IDENTITY,
                ep + out_dir * (er * 0.68),
            ),
        ));
    }

    let mut eye_mat = StandardMaterial::from_hex(bp.eye_hex)
        .with_roughness(0.12)
        .with_emissive(if is_arthropod { 1.85 } else { 0.85 });
    eye_mat.clearcoat = 0.95;
    eye_mat.clearcoat_roughness = 0.05;
    let pupil_mat = StandardMaterial::from_hex(0x07090e).with_roughness(0.08);

    let mut accent_meshes = Vec::with_capacity(2);
    if let Some(m) =
        merge_rigid_skinned_parts("creature_eyes", &eye_parts, skeleton.clone(), eye_mat)
    {
        accent_meshes.push(m);
    }
    if let Some(m) =
        merge_rigid_skinned_parts("creature_pupils", &pupil_parts, skeleton.clone(), pupil_mat)
    {
        accent_meshes.push(m);
    }

    GeneratedCharacter {
        rig,
        skeleton,
        body_mesh,
        body_maps: SurfaceMaps::default(),
        accent_maps: vec![SurfaceMaps::default(); accent_meshes.len()],
        accent_meshes,
        limbs,
        tail_bones,
        head_bones,
        humanoid_rig: None,
        voxel_size: extracted.grid.voxel_size,
        interior_voxel_count: binding.interior_voxel_count,
    }
}
