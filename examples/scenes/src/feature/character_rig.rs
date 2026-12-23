//! Feature scene `character-rig`: procedurally rigged and skinned articulated automaton walking on
//! a stepped/sloped stage with a glowing orbiting look-at target orb, showcasing `relic-anim`
//! (`BlendSpace1D`, Bollo/Holden `Inertializer`, `MotionDatabase` matching, analytic Two-Bone Foot
//! IK, distributed Look-At IK, swing-twist forearm bones, and deterministic `SpringBoneChain` cape)
//! alongside GPU Dual-Quaternion Skinning (`SkinningMode::DualQuaternion` vs `LinearBlend`).

use std::f32::consts::{PI, TAU};

#[cfg(feature = "anim")]
use relic_anim::{
    BlendSpace1D, BoneTrack, Inertializer, LocalPose, LookAtBone, LookAtConfig, ModelPose,
    MotionDatabase, MotionQuery, PoseClip, Rig, SpringBoneChain, SpringBoneCollider,
    SpringBoneConfig, TrajectoryPredictor, TwoBoneIkConfig, apply_twist_bone, solve_look_at_chain,
    solve_two_bone_ik,
};
#[cfg(feature = "anim")]
use relic_core::LoopMode;
use relic_core::glam::{Mat4, Vec3};
#[cfg(feature = "anim")]
use relic_core::glam::{Quat, Vec2};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, HemisphereLight, Mesh, MeshData, NodeId,
    PointLight, Scene, Skeleton, SkinnedMesh, SkinningMode, SphereGeometry, StandardMaterial,
    Texture2D, Transform, Vertex,
};

use super::{
    AntiAliasing, Control, ControlInput, FeatureInfo, FeatureScene, FeatureToneMapping, Readout,
};
use crate::perf::CameraPreset;

const BACKGROUND_HEX: u32 = 0x10131a;
const SPEED_RANGE: (f32, f32) = (0.0, 3.8);
const WIND_RANGE: (f32, f32) = (0.0, 1.5);
const DEFAULT_SPEED: f32 = 1.65;
const DEFAULT_WIND: f32 = 0.55;

// Bone indices in topological order (`parent < child`).
const B_HIPS: usize = 0;
const B_SPINE: usize = 1;
const B_CHEST: usize = 2;
const B_NECK: usize = 3;
const B_HEAD: usize = 4;
const B_L_THIGH: usize = 5;
const B_L_CALF: usize = 6;
const B_L_FOOT: usize = 7;
const B_R_THIGH: usize = 8;
const B_R_CALF: usize = 9;
const B_R_FOOT: usize = 10;
const B_L_UPPER_ARM: usize = 11;
const B_L_FOREARM: usize = 12;
const B_L_TWIST: usize = 13;
const B_L_HAND: usize = 14;
const B_R_UPPER_ARM: usize = 15;
const B_R_FOREARM: usize = 16;
const B_R_TWIST: usize = 17;
const B_R_HAND: usize = 18;
const B_CAPE_0: usize = 19;
const B_CAPE_1: usize = 20;
const B_CAPE_2: usize = 21;
const B_CAPE_3: usize = 22;
const B_CAPE_4: usize = 23;
const BONE_COUNT: usize = 24;

const BONE_SPECS: [(&str, Option<usize>, [f32; 3]); BONE_COUNT] = [
    ("hips", None, [0.0, 0.96, 0.0]),
    ("spine", Some(B_HIPS), [0.0, 0.22, 0.0]),
    ("chest", Some(B_SPINE), [0.0, 0.24, 0.0]),
    ("neck", Some(B_CHEST), [0.0, 0.17, 0.0]),
    ("head", Some(B_NECK), [0.0, 0.13, 0.0]),
    ("l_thigh", Some(B_HIPS), [-0.13, -0.04, 0.0]),
    ("l_calf", Some(B_L_THIGH), [0.0, -0.45, 0.02]),
    ("l_foot", Some(B_L_CALF), [0.0, -0.45, 0.0]),
    ("r_thigh", Some(B_HIPS), [0.13, -0.04, 0.0]),
    ("r_calf", Some(B_R_THIGH), [0.0, -0.45, 0.02]),
    ("r_foot", Some(B_R_CALF), [0.0, -0.45, 0.0]),
    ("l_upper_arm", Some(B_CHEST), [-0.25, 0.13, 0.0]),
    ("l_forearm", Some(B_L_UPPER_ARM), [0.0, -0.27, 0.02]),
    ("l_twist", Some(B_L_FOREARM), [0.0, -0.14, 0.0]),
    ("l_hand", Some(B_L_TWIST), [0.0, -0.14, 0.0]),
    ("r_upper_arm", Some(B_CHEST), [0.25, 0.13, 0.0]),
    ("r_forearm", Some(B_R_UPPER_ARM), [0.0, -0.27, 0.02]),
    ("r_twist", Some(B_R_FOREARM), [0.0, -0.14, 0.0]),
    ("r_hand", Some(B_R_TWIST), [0.0, -0.14, 0.0]),
    ("cape_0", Some(B_CHEST), [0.0, 0.15, -0.15]),
    ("cape_1", Some(B_CAPE_0), [0.0, -0.24, -0.04]),
    ("cape_2", Some(B_CAPE_1), [0.0, -0.25, -0.04]),
    ("cape_3", Some(B_CAPE_2), [0.0, -0.25, -0.03]),
    ("cape_4", Some(B_CAPE_3), [0.0, -0.24, -0.03]),
];

type SkinnedMeshBuild = (MeshData, Vec<[u16; 4]>, Vec<[f32; 4]>);

/// Analytical height of the stepped/sloped stage under world `(x, z)` so Foot IK plants cleanly.
fn stage_height(x: f32, z: f32) -> f32 {
    let step_t = ((-x - 0.01) / 0.10).clamp(0.0, 1.0);
    let smooth_step = step_t * step_t * (3.0 - 2.0 * step_t);
    let slope = (z * 0.14).clamp(-0.06, 0.10);
    (smooth_step * 0.15 + slope).max(0.0)
}

/// Bind-pose world position of every bone in `BONE_SPECS`.
fn bind_world_positions() -> [Vec3; BONE_COUNT] {
    let mut pos = [Vec3::ZERO; BONE_COUNT];
    for i in 0..BONE_COUNT {
        let (_, parent, offset) = BONE_SPECS[i];
        let local = Vec3::from_array(offset);
        pos[i] = match parent {
            Some(p) => pos[p] + local,
            None => local,
        };
    }
    pos
}

/// Appends a tapered capsule-like tube between `a` and `b` with smooth dual-bone weights.
#[expect(
    clippy::too_many_arguments,
    reason = "procedural skinned limb tube builder takes endpoints, radii, rings, and bone pair"
)]
fn append_skinned_tube(
    verts: &mut Vec<Vertex>,
    joints: &mut Vec<[u16; 4]>,
    weights: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u16>,
    a: Vec3,
    b: Vec3,
    radius_a: f32,
    radius_b: f32,
    bone_a: u16,
    bone_b: u16,
    rings: u16,
    sides: u16,
) {
    let axis = b - a;
    let len = axis.length();
    if len < 1e-5 {
        return;
    }
    let dir = axis / len;
    let up = if dir.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let t0 = dir.cross(up).normalize();
    let t1 = dir.cross(t0).normalize();
    let base = verts.len() as u16;

    for r in 0..=rings {
        let v = f32::from(r) / f32::from(rings);
        let center = a.lerp(b, v);
        let end_taper = if r == 0 || r == rings { 0.82 } else { 1.0 };
        let rad = (radius_a + (radius_b - radius_a) * v) * end_taper;
        let wb = v * v * (3.0 - 2.0 * v);
        let wa = 1.0 - wb;
        let (jt, wt) = if bone_a == bone_b {
            ([bone_a, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else {
            ([bone_a, bone_b, 0, 0], [wa, wb, 0.0, 0.0])
        };

        for s in 0..=sides {
            let u = f32::from(s) / f32::from(sides);
            let ang = u * TAU;
            let (sa, ca) = ang.sin_cos();
            let radial = t0 * ca + t1 * sa;
            let p = center + radial * rad;
            verts.push(Vertex {
                pos: p.to_array(),
                normal: radial.to_array(),
                uv: [u, v],
            });
            joints.push(jt);
            weights.push(wt);
        }
    }

    let stride = sides + 1;
    for r in 0..rings {
        for s in 0..sides {
            let i0 = base + r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
}

/// Appends an ellipsoid rigidly weighted to `bone`.
fn append_skinned_sphere(
    verts: &mut Vec<Vertex>,
    joints: &mut Vec<[u16; 4]>,
    weights: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u16>,
    center: Vec3,
    scale: Vec3,
    bone: u16,
    rings: u16,
    sides: u16,
) {
    let base = verts.len() as u16;
    let jt = [bone, 0, 0, 0];
    let wt = [1.0, 0.0, 0.0, 0.0];
    for r in 0..=rings {
        let v = f32::from(r) / f32::from(rings);
        let phi = v * PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=sides {
            let u = f32::from(s) / f32::from(sides);
            let theta = u * TAU;
            let (st, ct) = theta.sin_cos();
            let unit = Vec3::new(sp * ct, cp, sp * st);
            let p = center + unit * scale;
            let n = (unit / scale.max(Vec3::splat(1e-4))).normalize();
            verts.push(Vertex {
                pos: p.to_array(),
                normal: n.to_array(),
                uv: [u, v],
            });
            joints.push(jt);
            weights.push(wt);
        }
    }
    let stride = sides + 1;
    for r in 0..rings {
        for s in 0..sides {
            let i0 = base + r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }
}

/// Builds the smoothly weighted humanoid automaton `MeshData` + skin joints/weights.
fn build_body_skinned_mesh(bind_pos: &[Vec3; BONE_COUNT]) -> SkinnedMeshBuild {
    let mut verts = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    let mut indices = Vec::new();

    // Torso: pelvis -> spine -> chest -> neck
    append_skinned_tube(
        &mut verts,
        &mut joints,
        &mut weights,
        &mut indices,
        bind_pos[B_HIPS] - Vec3::new(0.0, 0.06, 0.0),
        bind_pos[B_SPINE],
        0.145,
        0.13,
        B_HIPS as u16,
        B_SPINE as u16,
        6,
        14,
    );
    append_skinned_tube(
        &mut verts,
        &mut joints,
        &mut weights,
        &mut indices,
        bind_pos[B_SPINE],
        bind_pos[B_CHEST] + Vec3::new(0.0, 0.14, 0.0),
        0.135,
        0.175,
        B_SPINE as u16,
        B_CHEST as u16,
        6,
        14,
    );
    append_skinned_tube(
        &mut verts,
        &mut joints,
        &mut weights,
        &mut indices,
        bind_pos[B_L_UPPER_ARM],
        bind_pos[B_R_UPPER_ARM],
        0.075,
        0.075,
        B_CHEST as u16,
        B_CHEST as u16,
        4,
        10,
    );
    append_skinned_tube(
        &mut verts,
        &mut joints,
        &mut weights,
        &mut indices,
        bind_pos[B_CHEST] + Vec3::new(0.0, 0.10, 0.0),
        bind_pos[B_HEAD],
        0.06,
        0.055,
        B_NECK as u16,
        B_HEAD as u16,
        4,
        10,
    );
    append_skinned_sphere(
        &mut verts,
        &mut joints,
        &mut weights,
        &mut indices,
        bind_pos[B_HEAD] + Vec3::new(0.0, 0.06, 0.01),
        Vec3::new(0.11, 0.13, 0.12),
        B_HEAD as u16,
        8,
        14,
    );
    // Forward visor crest so head Look-At orientation reads cleanly.
    append_skinned_sphere(
        &mut verts,
        &mut joints,
        &mut weights,
        &mut indices,
        bind_pos[B_HEAD] + Vec3::new(0.0, 0.07, 0.115),
        Vec3::new(0.075, 0.032, 0.04),
        B_HEAD as u16,
        5,
        10,
    );

    // Legs (smoothly weighted across thigh -> calf -> foot)
    for &(thigh, calf, foot) in &[
        (B_L_THIGH, B_L_CALF, B_L_FOOT),
        (B_R_THIGH, B_R_CALF, B_R_FOOT),
    ] {
        append_skinned_tube(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[thigh],
            bind_pos[calf],
            0.082,
            0.064,
            thigh as u16,
            calf as u16,
            8,
            12,
        );
        append_skinned_tube(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[calf],
            bind_pos[foot],
            0.062,
            0.048,
            calf as u16,
            foot as u16,
            8,
            12,
        );
        append_skinned_tube(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[foot] + Vec3::new(0.0, 0.01, -0.05),
            bind_pos[foot] + Vec3::new(0.0, -0.02, 0.15),
            0.055,
            0.046,
            foot as u16,
            foot as u16,
            4,
            10,
        );
    }

    // Arms with forearm twist bone (`forearm -> twist -> hand`) showcasing DQS vs LBS.
    for &(upper, fore, twist, hand) in &[
        (B_L_UPPER_ARM, B_L_FOREARM, B_L_TWIST, B_L_HAND),
        (B_R_UPPER_ARM, B_R_FOREARM, B_R_TWIST, B_R_HAND),
    ] {
        append_skinned_sphere(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[upper],
            Vec3::splat(0.075),
            upper as u16,
            6,
            10,
        );
        append_skinned_tube(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[upper],
            bind_pos[fore],
            0.058,
            0.050,
            upper as u16,
            fore as u16,
            8,
            12,
        );
        append_skinned_tube(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[fore],
            bind_pos[twist],
            0.050,
            0.046,
            fore as u16,
            twist as u16,
            6,
            12,
        );
        append_skinned_tube(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[twist],
            bind_pos[hand],
            0.046,
            0.042,
            twist as u16,
            hand as u16,
            6,
            12,
        );
        append_skinned_sphere(
            &mut verts,
            &mut joints,
            &mut weights,
            &mut indices,
            bind_pos[hand] - Vec3::new(0.0, 0.04, 0.0),
            Vec3::new(0.042, 0.058, 0.032),
            hand as u16,
            6,
            10,
        );
    }

    (MeshData::new(verts, indices), joints, weights)
}

/// Builds a smoothly weighted 5-bone flowing cape ribbon anchored at `B_CAPE_0..=B_CAPE_4`.
fn build_cape_skinned_mesh(bind_pos: &[Vec3; BONE_COUNT]) -> SkinnedMeshBuild {
    let cols: u16 = 8;
    let rows: u16 = 16;
    let cape_bones = [B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4];
    let vcount = usize::from(rows + 1) * usize::from(cols + 1);
    let mut verts = Vec::with_capacity(vcount);
    let mut joints = Vec::with_capacity(vcount);
    let mut weights = Vec::with_capacity(vcount);
    let mut indices = Vec::with_capacity(usize::from(rows) * usize::from(cols) * 6);

    for r in 0..=rows {
        let v = f32::from(r) / f32::from(rows);
        let seg_f = v * (cape_bones.len() - 1) as f32;
        let seg = (seg_f.floor() as usize).min(cape_bones.len() - 2);
        let frac = (seg_f - seg as f32).clamp(0.0, 1.0);
        let center = bind_pos[cape_bones[seg]].lerp(bind_pos[cape_bones[seg + 1]], frac);
        let half_w = 0.21 + 0.16 * v;
        let jt = [cape_bones[seg] as u16, cape_bones[seg + 1] as u16, 0, 0];
        let wt = [1.0 - frac, frac, 0.0, 0.0];

        for c in 0..=cols {
            let u = f32::from(c) / f32::from(cols);
            let x_off = (u * 2.0 - 1.0) * half_w;
            let curve_z = -(u * 2.0 - 1.0).powi(2) * 0.045;
            verts.push(Vertex {
                pos: [center.x + x_off, center.y, center.z + curve_z],
                normal: [0.0, 0.12, -0.99],
                uv: [u, v],
            });
            joints.push(jt);
            weights.push(wt);
        }
    }

    let stride = cols + 1;
    for r in 0..rows {
        for c in 0..cols {
            let i0 = r * stride + c;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    (MeshData::new(verts, indices), joints, weights)
}

/// Procedural checkered slate floor texture so stride motion and stage contours read clearly.
fn stage_slate_texture() -> Texture2D {
    const SIDE: u32 = 128;
    let mut rgba = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let tile = ((x / 32) + (y / 32)) % 2 == 0;
            let grout = x % 32 == 0 || y % 32 == 0;
            let grain = hash((x * 13 + y * 29) as i32, 77) * 10.0;
            let base = if grout {
                24.0
            } else if tile {
                56.0 + grain
            } else {
                42.0 + grain
            };
            rgba.extend_from_slice(&[
                (base * 0.96).min(255.0) as u8,
                (base * 1.00).min(255.0) as u8,
                (base * 1.08).min(255.0) as u8,
                255,
            ]);
        }
    }
    Texture2D::from_rgba8(SIDE, SIDE, rgba).with_anisotropy(8)
}

/// Builds the stepped/sloped stage floor mesh matching `stage_height(x, z)`.
fn build_stage_mesh() -> MeshData {
    const NX: u16 = 36;
    const NZ: u16 = 36;
    const HALF: f32 = 2.6;
    let mut verts = Vec::with_capacity(usize::from(NX + 1) * usize::from(NZ + 1));
    let mut indices = Vec::with_capacity(usize::from(NX) * usize::from(NZ) * 6);
    let eps = 0.04;

    for iz in 0..=NZ {
        let v = f32::from(iz) / f32::from(NZ);
        let z = (v * 2.0 - 1.0) * HALF;
        for ix in 0..=NX {
            let u = f32::from(ix) / f32::from(NX);
            let x = (u * 2.0 - 1.0) * HALF;
            let y = stage_height(x, z);
            let dhx = (stage_height(x + eps, z) - stage_height(x - eps, z)) / (2.0 * eps);
            let dhz = (stage_height(x, z + eps) - stage_height(x, z - eps)) / (2.0 * eps);
            let n = Vec3::new(-dhx, 1.0, -dhz).normalize();
            verts.push(Vertex {
                pos: [x, y, z],
                normal: n.to_array(),
                uv: [u * 6.0, v * 6.0],
            });
        }
    }
    let stride = NX + 1;
    for iz in 0..NZ {
        for ix in 0..NX {
            let i0 = iz * stride + ix;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    MeshData::new(verts, indices)
}

#[cfg(feature = "anim")]
fn build_locomotion_clip(
    name: &str,
    rig: &Rig,
    duration: f32,
    stride_rad: f32,
    arm_rad: f32,
    bob_m: f32,
    lean_rad: f32,
) -> PoseClip {
    let steps = 16usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut hips_p = Vec::with_capacity(steps + 1);
    let mut hips_r = Vec::with_capacity(steps + 1);
    let mut spine_r = Vec::with_capacity(steps + 1);
    let mut l_thigh_r = Vec::with_capacity(steps + 1);
    let mut l_calf_r = Vec::with_capacity(steps + 1);
    let mut r_thigh_r = Vec::with_capacity(steps + 1);
    let mut r_calf_r = Vec::with_capacity(steps + 1);
    let mut l_arm_r = Vec::with_capacity(steps + 1);
    let mut l_fore_r = Vec::with_capacity(steps + 1);
    let mut r_arm_r = Vec::with_capacity(steps + 1);
    let mut r_fore_r = Vec::with_capacity(steps + 1);

    let hips_bind = rig.bind_transform(B_HIPS).position;
    for k in 0..=steps {
        let frac = k as f32 / steps as f32;
        let phase = frac * TAU;
        times.push(frac * duration);
        let s = phase.sin();
        let c = phase.cos();
        let bob = (phase * 2.0).cos() * bob_m;
        hips_p.push(hips_bind + Vec3::new(s * bob_m * 0.6, bob, 0.0));
        hips_r.push(Quat::from_rotation_y(s * stride_rad * 0.10));
        spine_r
            .push(Quat::from_rotation_x(lean_rad) * Quat::from_rotation_y(-s * stride_rad * 0.12));

        l_thigh_r.push(Quat::from_rotation_x(-s * stride_rad));
        l_calf_r.push(Quat::from_rotation_x(
            ((-c).max(0.0) * stride_rad * 1.15).max(0.08),
        ));
        r_thigh_r.push(Quat::from_rotation_x(s * stride_rad));
        r_calf_r.push(Quat::from_rotation_x(
            (c.max(0.0) * stride_rad * 1.15).max(0.08),
        ));

        l_arm_r.push(Quat::from_rotation_x(s * arm_rad) * Quat::from_rotation_z(0.14));
        l_fore_r.push(
            Quat::from_rotation_x(-(0.35 + (s * 0.5 + 0.5) * arm_rad * 0.7))
                * Quat::from_rotation_y(s * 0.95),
        );
        r_arm_r.push(Quat::from_rotation_x(-s * arm_rad) * Quat::from_rotation_z(-0.14));
        r_fore_r.push(
            Quat::from_rotation_x(-(0.35 + (-s * 0.5 + 0.5) * arm_rad * 0.7))
                * Quat::from_rotation_y(-s * 0.95),
        );
    }

    PoseClip::from_tracks(
        name,
        vec![
            BoneTrack::new(B_HIPS)
                .with_translations(times.clone(), hips_p)
                .with_rotations(times.clone(), hips_r),
            BoneTrack::new(B_SPINE).with_rotations(times.clone(), spine_r),
            BoneTrack::new(B_L_THIGH).with_rotations(times.clone(), l_thigh_r),
            BoneTrack::new(B_L_CALF).with_rotations(times.clone(), l_calf_r),
            BoneTrack::new(B_R_THIGH).with_rotations(times.clone(), r_thigh_r),
            BoneTrack::new(B_R_CALF).with_rotations(times.clone(), r_calf_r),
            BoneTrack::new(B_L_UPPER_ARM).with_rotations(times.clone(), l_arm_r),
            BoneTrack::new(B_L_FOREARM).with_rotations(times.clone(), l_fore_r),
            BoneTrack::new(B_R_UPPER_ARM).with_rotations(times.clone(), r_arm_r),
            BoneTrack::new(B_R_FOREARM).with_rotations(times, r_fore_r),
        ],
    )
}

#[cfg(feature = "anim")]
struct AnimRuntime {
    rig: Rig,
    clips: Vec<PoseClip>,
    blend_space: BlendSpace1D,
    motion_db: MotionDatabase,
    trajectory: TrajectoryPredictor,
    inertial: Inertializer,
    cape: SpringBoneChain,
    scratch_pose: LocalPose,
    raw_pose: LocalPose,
    prev_pose: LocalPose,
    prev_prev_pose: LocalPose,
    local_pose: LocalPose,
    prev_model: ModelPose,
    model_pose: ModelPose,
    mm_clip: usize,
    mm_time: f32,
    mm_search_accum: f32,
    last_motion_match: bool,
    last_dt: f32,
}

#[cfg(feature = "anim")]
impl AnimRuntime {
    fn new() -> Option<Self> {
        let mut builder = Rig::builder();
        for (i, &(name, parent, offset)) in BONE_SPECS.iter().enumerate() {
            let tf = Transform::from_xyz(offset[0], offset[1], offset[2]);
            let idx = match parent {
                None => builder.add_root(name, tf),
                Some(p) => builder.add_bone(name, p, tf),
            };
            if idx != i {
                return None;
            }
        }
        let rig = builder.build().ok()?;

        let clips = vec![
            build_locomotion_clip("idle", &rig, 1.8, 0.04, 0.06, 0.012, 0.02),
            build_locomotion_clip("walk", &rig, 0.95, 0.42, 0.46, 0.035, 0.07),
            build_locomotion_clip("run", &rig, 0.62, 0.72, 0.85, 0.055, 0.16),
        ];

        let blend_space = BlendSpace1D::new()
            .with_sample(0.0, 0)
            .with_sample(1.5, 1)
            .with_sample(3.8, 2);

        let mut db_builder =
            MotionDatabase::builder(B_HIPS, B_L_FOOT, B_R_FOOT).with_sample_fps(20.0);
        for (idx, clip) in clips.iter().enumerate() {
            db_builder.add_clip(idx, clip, LoopMode::Loop, &rig);
        }
        let motion_db = db_builder.build();

        let cape = SpringBoneChain::new(
            vec![B_CAPE_0, B_CAPE_1, B_CAPE_2, B_CAPE_3, B_CAPE_4],
            SpringBoneConfig::new()
                .with_stiffness(18.0)
                .with_damping(6.0)
                .with_gravity(Vec3::new(0.0, -9.81, 0.0))
                .with_max_cone_angle(1.15)
                .with_hit_radius(0.05),
        );

        let local_pose = LocalPose::from_rig(&rig);
        let mut model_pose = ModelPose::from_rig(&rig);
        model_pose.compute_from(&rig, &local_pose);

        Some(Self {
            scratch_pose: local_pose.clone(),
            raw_pose: local_pose.clone(),
            prev_pose: local_pose.clone(),
            prev_prev_pose: local_pose.clone(),
            local_pose,
            prev_model: model_pose.clone(),
            model_pose,
            rig,
            clips,
            blend_space,
            motion_db,
            trajectory: TrajectoryPredictor::new().with_half_lives(0.22, 0.14),
            inertial: Inertializer::new(BONE_COUNT, 0.10),
            cape,
            mm_clip: 1,
            mm_time: 0.0,
            mm_search_accum: 0.0,
            last_motion_match: false,
            last_dt: 1.0 / 60.0,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "character animation step coordinates dt, speed, wind, toggles, orb target, and scene"
    )]
    fn step(
        &mut self,
        dt: f32,
        time: f32,
        speed: f32,
        wind: f32,
        foot_ik: bool,
        motion_match: bool,
        orb_pos: Vec3,
        skeleton: &Skeleton,
        scene: &mut Scene,
    ) {
        let safe_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.05)
        } else {
            1.0 / 60.0
        };

        if motion_match != self.last_motion_match {
            self.last_motion_match = motion_match;
            self.mm_search_accum = 1.0;
        }

        // 1. Base locomotion pose (BlendSpace1D or Motion Matching + Inertializer).
        if motion_match {
            let desired_vel = Vec2::new(0.0, speed);
            self.trajectory.step(safe_dt, desired_vel, 0.0);
            self.mm_search_accum += safe_dt;
            if self.mm_search_accum >= 0.18 {
                self.mm_search_accum = 0.0;
                let query = MotionQuery::from_poses_and_predictor(
                    &self.motion_db,
                    &self.rig,
                    &self.prev_model,
                    &self.model_pose,
                    self.last_dt,
                    &self.trajectory,
                    desired_vel,
                    0.0,
                );
                if let Some(hit) = self.motion_db.search(&query)
                    && (hit.clip_index != self.mm_clip || (hit.time - self.mm_time).abs() > 0.18)
                {
                    if let Some(clip) = self.clips.get(hit.clip_index) {
                        clip.sample_into(
                            &self.rig,
                            hit.time,
                            LoopMode::Loop,
                            &mut self.scratch_pose,
                        );
                        self.inertial.transition(
                            &self.prev_pose,
                            &self.prev_prev_pose,
                            self.last_dt,
                            &self.scratch_pose,
                        );
                    }
                    self.mm_clip = hit.clip_index;
                    self.mm_time = hit.time;
                }
            }
            if let Some(clip) = self.clips.get(self.mm_clip) {
                self.mm_time = (self.mm_time + safe_dt).rem_euclid(clip.duration.max(1e-4));
                clip.sample_into(&self.rig, self.mm_time, LoopMode::Loop, &mut self.raw_pose);
            }
        } else {
            self.blend_space.evaluate(
                safe_dt,
                speed,
                &self.rig,
                &self.clips,
                &mut self.scratch_pose,
                &mut self.raw_pose,
            );
        }

        self.local_pose.copy_from(&self.raw_pose);
        self.inertial
            .update_and_apply(safe_dt, &mut self.local_pose);
        self.prev_prev_pose.copy_from(&self.prev_pose);
        self.prev_pose.copy_from(&self.local_pose);
        self.last_dt = safe_dt;

        // 2. Forearm twist-bone redistribution (swing-twist).
        apply_twist_bone(
            &self.rig,
            &mut self.local_pose,
            B_L_FOREARM,
            B_L_TWIST,
            Vec3::NEG_Y,
            0.55,
        );
        apply_twist_bone(
            &self.rig,
            &mut self.local_pose,
            B_R_FOREARM,
            B_R_TWIST,
            Vec3::NEG_Y,
            0.55,
        );

        // 3. Forward kinematics.
        self.prev_model.clone_from(&self.model_pose);
        self.model_pose.compute_from(&self.rig, &self.local_pose);

        // 4. Analytic Two-Bone Foot IK onto the stepped/sloped stage floor.
        if foot_ik {
            let l_pos = self.model_pose.transform(B_L_FOOT).position;
            let r_pos = self.model_pose.transform(B_R_FOOT).position;
            let l_floor = stage_height(l_pos.x, l_pos.z) + 0.06;
            let r_floor = stage_height(r_pos.x, r_pos.z) + 0.06;
            let min_foot_y = l_floor.min(r_floor);
            let hip_tf = self
                .local_pose
                .get(B_HIPS)
                .copied()
                .unwrap_or(Transform::IDENTITY);
            let hip_adj = (min_foot_y - 0.03).clamp(-0.08, 0.10);
            self.local_pose.set(
                B_HIPS,
                Transform {
                    position: hip_tf.position + Vec3::new(0.0, hip_adj, 0.0),
                    ..hip_tf
                },
            );
            self.model_pose.compute_from(&self.rig, &self.local_pose);

            let l_target = Vec3::new(l_pos.x, l_pos.y.max(l_floor), l_pos.z);
            let r_target = Vec3::new(r_pos.x, r_pos.y.max(r_floor), r_pos.z);
            let l_ik = TwoBoneIkConfig::new(
                B_L_THIGH,
                B_L_CALF,
                B_L_FOOT,
                l_target,
                Vec3::new(-0.14, 0.55, 0.95),
            );
            let r_ik = TwoBoneIkConfig::new(
                B_R_THIGH,
                B_R_CALF,
                B_R_FOOT,
                r_target,
                Vec3::new(0.14, 0.55, 0.95),
            );
            solve_two_bone_ik(&self.rig, &mut self.local_pose, &mut self.model_pose, &l_ik);
            solve_two_bone_ik(&self.rig, &mut self.local_pose, &mut self.model_pose, &r_ik);
        }

        // 5. Distributed Look-At IK across spine -> neck -> head tracking the glowing orb.
        let look_chain = [
            LookAtBone::new(B_SPINE, 0.25, 0.35, 0.20),
            LookAtBone::new(B_NECK, 0.35, 0.45, 0.30),
            LookAtBone::new(B_HEAD, 0.40, 0.70, 0.45),
        ];
        let look_cfg = LookAtConfig::new().with_axes(Vec3::Z, Vec3::Y);
        solve_look_at_chain(
            &self.rig,
            &mut self.local_pose,
            &mut self.model_pose,
            &look_chain,
            orb_pos,
            &look_cfg,
        );

        // 6. Deterministic Spring Bones for the 5-bone flowing cape against torso capsule collider.
        let gust = (time * 2.1).sin() * 0.35 + (time * 3.7).cos() * 0.2;
        let wind_vec = Vec3::new(wind * 3.4 * gust, wind * 0.7, -wind * (4.8 + speed * 1.2));
        self.cape.config_mut().wind = wind_vec;
        let torso_a = self.model_pose.transform(B_HIPS).position;
        let torso_b = self.model_pose.transform(B_CHEST).position + Vec3::new(0.0, 0.10, 0.0);
        let colliders = [SpringBoneCollider::Capsule {
            start: torso_a,
            end: torso_b,
            radius: 0.19,
        }];
        self.cape.step(
            safe_dt,
            &self.rig,
            &mut self.local_pose,
            &mut self.model_pose,
            &colliders,
        );

        // 7. Write final solved pose into Scene's Skeleton nodes.
        self.model_pose.apply_to_scene(&self.rig, skeleton, scene);
    }
}

/// Interactive Wave 13 showcase for `relic-anim` + GPU Dual-Quaternion Skinning (`DQS`).
pub struct CharacterRig {
    scene: Scene,
    skeleton: Skeleton,
    body_node: NodeId,
    cape_node: NodeId,
    orb_node: NodeId,
    orb_light: usize,
    #[cfg(feature = "anim")]
    anim: Option<AnimRuntime>,
    dqs: bool,
    foot_ik: bool,
    motion_match: bool,
    speed: f32,
    wind: f32,
    animate: bool,
    time: f32,
}

impl CharacterRig {
    /// Static registry metadata for `"character-rig"`.
    pub const INFO: FeatureInfo = FeatureInfo {
        id: "character-rig",
        title: "Character Rig",
        summary: "relic-anim IK, inertialization, spring cape & GPU Dual-Quaternion Skinning",
        background_hex: BACKGROUND_HEX,
        home: CameraPreset {
            focus: Vec3::new(0.0, 0.92, 0.0),
            distance: 3.35,
            yaw: 0.56,
            pitch: 0.22,
            fov_y: 42.0_f32.to_radians(),
        },
    };

    /// Builds the rigged character, stepped stage, glowing look-at orb, and animation runtime.
    pub fn new() -> Self {
        let mut scene = Scene::new();
        scene.set_ambient_light(AmbientLight::new(0x222836, 0.55));
        scene.set_hemisphere_light(Some(HemisphereLight::new(0x7ca2d6, 0x2a2320, 0.65)));

        let key = DirectionalLight::new(Vec3::new(-0.55, -0.82, -0.45), 3.2)
            .with_color_hex(0xfff0d8)
            .with_cast_shadow(true);
        scene.add_directional_light(key);
        scene.add_directional_light(
            DirectionalLight::new(Vec3::new(0.65, -0.30, 0.70), 1.6).with_color_hex(0x6ca8ff),
        );

        let slate_tex = scene.add_texture(stage_slate_texture());
        scene.add_mesh(
            Mesh::new(
                build_stage_mesh().into(),
                StandardMaterial::from_hex(0xd0d6e0)
                    .with_albedo_map(slate_tex)
                    .with_roughness(0.58)
                    .with_metallic(0.08),
            )
            .with_name("stage-floor"),
        );
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.025, 0.018, 2.2),
                StandardMaterial::from_hex(0x52a8ff)
                    .with_emissive(1.8)
                    .with_roughness(0.3),
            )
            .with_xyz(-0.06, 0.08, 0.0),
        );

        let mut joints = Vec::with_capacity(BONE_COUNT);
        for &(name, parent, offset) in &BONE_SPECS {
            let tf = Transform::from_xyz(offset[0], offset[1], offset[2]);
            let nid = match parent {
                Some(p) => scene.add_group_to(joints[p], name, tf),
                None => scene.add_group(name, tf),
            };
            joints.push(nid);
        }
        let bind_pos = bind_world_positions();
        let inv_binds: Vec<Mat4> = bind_pos
            .iter()
            .map(|&p| Mat4::from_translation(-p))
            .collect();
        let skeleton = Skeleton::new(joints, inv_binds);

        let (body_mesh, body_joints, body_weights) = build_body_skinned_mesh(&bind_pos);
        let body_mat = StandardMaterial::from_hex(0xc8d2de)
            .with_metallic(0.68)
            .with_roughness(0.28);
        let body_node = scene.add_skinned_mesh(
            SkinnedMesh::new(
                body_mesh,
                body_joints,
                body_weights,
                skeleton.clone(),
                body_mat,
            )
            .with_name("automaton-body")
            .with_skinning_mode(SkinningMode::DualQuaternion),
        );

        let (cape_mesh, cape_joints, cape_weights) = build_cape_skinned_mesh(&bind_pos);
        let cape_mat = StandardMaterial::from_hex(0x7a1220)
            .with_roughness(0.84)
            .with_metallic(0.02)
            .with_double_sided(true);
        let cape_node = scene.add_skinned_mesh(
            SkinnedMesh::new(
                cape_mesh,
                cape_joints,
                cape_weights,
                skeleton.clone(),
                cape_mat,
            )
            .with_name("automaton-cape")
            .with_skinning_mode(SkinningMode::DualQuaternion),
        );

        let orb_start = Vec3::new(0.85, 1.55, 0.95);
        let orb_node = scene.add_mesh(
            Mesh::new(
                SphereGeometry::new(0.085, 16),
                StandardMaterial::from_hex(0xffb84d)
                    .with_emissive(4.5)
                    .with_roughness(0.15),
            )
            .with_position(orb_start),
        );
        let orb_light = scene.add_point_light(PointLight::new(orb_start, 0xffb84d, 4.2, 5.5));

        #[cfg(feature = "anim")]
        let anim = AnimRuntime::new();

        let mut this = Self {
            scene,
            skeleton,
            body_node,
            cape_node,
            orb_node,
            orb_light,
            #[cfg(feature = "anim")]
            anim,
            dqs: true,
            foot_ik: true,
            motion_match: false,
            speed: DEFAULT_SPEED,
            wind: DEFAULT_WIND,
            animate: true,
            time: 0.0,
        };
        this.advance_pose(1.0 / 60.0);
        this
    }

    fn orb_position(time: f32) -> Vec3 {
        let ang = time * 0.72 + 0.75;
        Vec3::new(
            ang.sin() * 1.15,
            1.58 + (time * 1.2).sin() * 0.18,
            0.72 + ang.cos() * 0.30,
        )
    }

    fn sync_skinning_mode(&mut self) {
        let mode = if self.dqs {
            SkinningMode::DualQuaternion
        } else {
            SkinningMode::LinearBlend
        };
        if let Some(entry) = self.scene.skinned_mesh_mut(self.body_node) {
            entry.set_skinning_mode(mode);
        }
        if let Some(entry) = self.scene.skinned_mesh_mut(self.cape_node) {
            entry.set_skinning_mode(mode);
        }
    }

    fn advance_pose(&mut self, dt: f32) {
        let orb_pos = Self::orb_position(self.time);
        if let Some(tf) = self.scene.graph_mut().transform_mut(self.orb_node) {
            tf.position = orb_pos;
        }
        if let Some(light) = self.scene.point_lights_mut().get_mut(self.orb_light) {
            light.position = orb_pos;
        }

        #[cfg(feature = "anim")]
        if let Some(anim) = &mut self.anim {
            anim.step(
                dt,
                self.time,
                self.speed,
                self.wind,
                self.foot_ik,
                self.motion_match,
                orb_pos,
                &self.skeleton,
                &mut self.scene,
            );
        }
        #[cfg(not(feature = "anim"))]
        {
            let _ = (dt, &self.skeleton);
        }
    }
}

impl Default for CharacterRig {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureScene for CharacterRig {
    fn scene(&self) -> &Scene {
        &self.scene
    }

    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        Some(AntiAliasing::Taa)
    }

    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        Some(FeatureToneMapping::AgX)
    }

    fn step(&mut self, dt: f32) {
        if !self.animate || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let step_dt = dt.min(0.05);
        self.time += step_dt;
        self.advance_pose(step_dt);
    }

    fn is_animating(&self) -> bool {
        self.animate
    }

    fn controls(&self) -> Vec<Control> {
        vec![
            Control::toggle("dqs", "Dual-Quaternion Skinning", self.dqs),
            Control::toggle("foot-ik", "Foot IK", self.foot_ik),
            Control::toggle("motion-match", "Motion Matching", self.motion_match),
            Control::slider(
                "speed",
                "Speed (m/s)",
                self.speed,
                SPEED_RANGE.0,
                SPEED_RANGE.1,
            ),
            Control::slider("wind", "Wind", self.wind, WIND_RANGE.0, WIND_RANGE.1),
            Control::toggle("animate", "Animate", self.animate),
        ]
    }

    fn apply(&mut self, id: &str, input: ControlInput<'_>) {
        match (id, input) {
            ("dqs", ControlInput::Toggle(on)) => {
                self.dqs = on;
                self.sync_skinning_mode();
            }
            ("foot-ik", ControlInput::Toggle(on)) => {
                self.foot_ik = on;
                self.advance_pose(1.0 / 60.0);
            }
            ("motion-match", ControlInput::Toggle(on)) => {
                self.motion_match = on;
                self.advance_pose(1.0 / 60.0);
            }
            ("speed", ControlInput::Slider(v)) if v.is_finite() => {
                self.speed = v.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
                self.advance_pose(1.0 / 60.0);
            }
            ("wind", ControlInput::Slider(v)) if v.is_finite() => {
                self.wind = v.clamp(WIND_RANGE.0, WIND_RANGE.1);
                self.advance_pose(1.0 / 60.0);
            }
            ("animate", ControlInput::Toggle(on)) => {
                self.animate = on;
            }
            _ => {}
        }
    }

    fn readouts(&self) -> Vec<Readout> {
        let skin = if self.dqs {
            "DQS (32 B/bone)"
        } else {
            "LBS (64 B/bone)"
        };
        let driver = if self.motion_match {
            "Motion Match + Inertial"
        } else {
            "BlendSpace1D + Inertial"
        };
        vec![
            Readout::new("Skinning", skin),
            Readout::new("Driver", driver),
            Readout::new("Rig", format!("{BONE_COUNT} bones")),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_drive_dqs_mode_ik_and_locomotion() {
        let mut s = CharacterRig::new();
        assert!(s.dqs);
        s.apply("dqs", ControlInput::Toggle(false));
        assert!(!s.dqs);
        for entry in s.scene().skinned_meshes() {
            assert_eq!(entry.skinning_mode(), SkinningMode::LinearBlend);
        }
        s.apply("dqs", ControlInput::Toggle(true));
        for entry in s.scene().skinned_meshes() {
            assert_eq!(entry.skinning_mode(), SkinningMode::DualQuaternion);
        }
        s.apply("motion-match", ControlInput::Toggle(true));
        s.apply("speed", ControlInput::Slider(3.2));
        s.apply("wind", ControlInput::Slider(1.1));
        for _ in 0..10 {
            s.step(1.0 / 60.0);
        }
        assert!(s.time > 0.15);
    }
}
