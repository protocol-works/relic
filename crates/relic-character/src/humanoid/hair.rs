//! Scalp hair: a volume grown out of the skull, cut along the hairline and combed into strands.

use std::f32::consts::PI;

use glam::Vec3;
use relic_core::color::mix_rgb;
use relic_core::math::{hash, smoothstep};
use relic_core::{
    MeshData, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial, Texture2D, TextureWrap,
};

use super::eyes::encode_srgb;
use super::head::skull;
use super::landmarks::Landmarks;
use super::params::{HairStyle, HumanoidBodyParams};
use super::rig::B_HEAD;
use super::skin::{above_hairline, noise};
use crate::character::hex_to_linear;
use crate::sdf::{Loft, LoftSection, SdfField, SdfPrimitive};
use crate::surface_nets::{SurfaceNetsConfig, extract_surface_nets};

const TEXTURE_SIZE: usize = 256;

/// Hair color after graying with age, as sRGB hex.
pub(super) fn grayed(p: &HumanoidBodyParams) -> u32 {
    let gray = 0.92 * smoothstep(38.0, 78.0, p.age);
    let mix = |shift: u32, silver: f32| {
        let c = ((p.hair_hex >> shift) & 0xff) as f32;
        ((c + (silver - c) * gray).clamp(0.0, 255.0) as u32) << shift
    };
    mix(16, 196.0) | mix(8, 193.0) | mix(0, 188.0)
}

/// Builds the hair mesh and its strand texture. `None` for a bald head.
pub(super) fn build_hair(
    p: &HumanoidBodyParams,
    lm: &Landmarks,
    skeleton: &Skeleton,
) -> Option<(SkinnedMesh, Texture2D)> {
    if p.hair == HairStyle::Bald {
        return None;
    }
    let hs = lm.hs;
    let field = hair_volume(p, lm);
    let mut mesh = extract_surface_nets(
        &field,
        &SurfaceNetsConfig::new()
            .with_voxel_size(0.0050 * hs)
            .with_smoothing_iterations(1)
            .with_iso_projection(0.9),
    )
    .mesh;
    let skull = SdfPrimitive::from(skull(p, lm, 0.0));
    trim(p.hair, lm, &skull, &mut mesh);

    let bone = B_HEAD as u16;
    let count = mesh.vertices.len();
    let mut material = StandardMaterial::from_hex(grayed(p))
        .with_roughness(0.46)
        .with_metallic(0.0)
        .with_rim(0.08);
    material.anisotropy = 0.65;
    material.sheen = 0.25;
    material.sheen_roughness = 0.40;
    material.sheen_color = mix_rgb(hex_to_linear(grayed(p)), [1.0, 0.92, 0.82], 0.20);
    let hair = SkinnedMesh::new(
        mesh,
        vec![[bone; 4]; count],
        vec![[1.0, 0.0, 0.0, 0.0]; count],
        skeleton.clone(),
        material,
    )
    .with_name("humanoid_hair")
    .with_skinning_mode(SkinningMode::DualQuaternion);
    Some((hair, strand_texture()))
}

fn hair_volume(p: &HumanoidBodyParams, lm: &Landmarks) -> SdfField {
    let hs = lm.hs;
    let at = |x: f32, h: f32, z: f32| lm.face(x, h, z);
    let mut f = SdfField::new();
    let depth = match p.hair {
        HairStyle::Bald | HairStyle::Buzz => 0.0030,
        HairStyle::Short => 0.0090,
        HairStyle::Bob => 0.0140,
        HairStyle::Bun | HairStyle::Ponytail => 0.0075,
    };
    f.add_union(skull(p, lm, depth * hs), 0.01 * hs);
    match p.hair {
        HairStyle::Bald | HairStyle::Buzz => {}
        HairStyle::Short => {
            // Fuller on top, swept up and to one side from the forehead.
            for (x, h, z, r) in [
                (0.012, 0.212, 0.020, Vec3::new(0.056, 0.032, 0.072)),
                (0.018, 0.202, 0.052, Vec3::new(0.046, 0.024, 0.036)),
                (-0.022, 0.208, 0.030, Vec3::new(0.044, 0.026, 0.058)),
            ] {
                f.add_union(SdfPrimitive::ellipsoid(at(x, h, z), r * hs), 0.018 * hs);
            }
        }
        HairStyle::Bob => {
            let sections = [
                // t, sides, front, back
                [0.00, 0.0800, 0.030, 0.092],
                [0.12, 0.0900, 0.040, 0.106],
                [0.45, 0.0940, 0.050, 0.116],
                [0.72, 0.0900, 0.058, 0.114],
                [0.88, 0.0800, 0.056, 0.102],
                [1.00, 0.0560, 0.052, 0.074],
            ]
            .map(|[t, side, front, back]| {
                LoftSection::new(t, side * hs, side * hs, front * hs, back * hs).with_exponent(2.3)
            });
            f.add_union(
                Loft::new(at(0.0, 0.006, 0.0), at(0.0, 0.212, 0.0), Vec3::Z, &sections)
                    .with_caps(0.010 * hs, 0.018 * hs),
                0.020 * hs,
            );
        }
        HairStyle::Bun => {
            f.add_union(
                SdfPrimitive::ellipsoid(
                    at(0.0, 0.182, -0.112),
                    Vec3::new(0.034, 0.032, 0.028) * hs,
                ),
                0.012 * hs,
            );
        }
        HairStyle::Ponytail => {
            let path = [
                (0.158, -0.104, 0.016),
                (0.166, -0.136, 0.019),
                (0.138, -0.160, 0.024),
                (0.088, -0.166, 0.025),
                (0.030, -0.158, 0.020),
                (-0.022, -0.148, 0.007),
            ];
            for pair in path.windows(2) {
                let ((h0, z0, r0), (h1, z1, r1)) = (pair[0], pair[1]);
                f.add_union(
                    SdfPrimitive::tapered_capsule(
                        at(0.0, h0, z0),
                        at(0.0, h1, z1),
                        r0 * hs,
                        r1 * hs,
                    ),
                    0.010 * hs,
                );
            }
        }
    }
    f
}

/// Combs the volume into strands and pulls it below the skin outside the hairline.
fn trim(style: HairStyle, lm: &Landmarks, skull: &SdfPrimitive, mesh: &mut MeshData) {
    let hs = lm.hs;
    let positions: Vec<Vec3> = mesh
        .vertices
        .iter()
        .map(|v| {
            let q = Vec3::from_array(v.pos);
            let n = Vec3::from_array(v.normal);
            let face = lm.to_face(q);
            let (over_scalp, outward) = skull.eval_with_gradient(q);
            let over_scalp = over_scalp / hs;

            // Locks: ridges that run down the head and drift with height.
            let angle = face.x.atan2(face.z);
            let comb = angle * 9.0 + 14.0 * (face.y - 0.1);
            let locks = noise(Vec3::new(comb + 40.0, face.y * 16.0, 3.0))
                + 0.5 * noise(Vec3::new(comb * 2.7 + 90.0, face.y * 30.0, 9.0))
                - 0.75;
            let relief = match style {
                HairStyle::Bald | HairStyle::Buzz => 0.0,
                HairStyle::Short => 0.0085,
                HairStyle::Bob => 0.0055,
                HairStyle::Bun | HairStyle::Ponytail => 0.0025,
            };
            // At the crown the strands meet and the ridges would pinch.
            let crown = smoothstep(0.012, 0.055, face.x.hypot(face.z + 0.010));

            // Full depth is reached some way behind the hairline.
            let inside = above_hairline(face);
            let grown = match style {
                HairStyle::Bob => {
                    // Curtains beside the face, open in front.
                    let open = 0.60 + 0.35 * smoothstep(0.17, 0.10, face.y);
                    let curtain = (angle.abs() - open) * 0.075;
                    inside.max(curtain)
                }
                // Hair that has left the scalp, like a tail, is not cut at the hairline.
                _ if face.z < 0.0 => inside.max((over_scalp - 0.020) * 0.8),
                _ => inside,
            };
            let ramp = match style {
                HairStyle::Buzz => 0.006,
                HairStyle::Bob => 0.022,
                _ => 0.024,
            };
            let keep = smoothstep(-0.002, ramp, grown);
            q + n * (locks * relief * crown * keep * hs)
                - outward * ((over_scalp + 0.005) * (1.0 - keep) * hs)
        })
        .collect();

    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| positions[usize::from(i)]);
        let n = (b - a).cross(c - a);
        for &i in tri {
            normals[usize::from(i)] += n;
        }
    }
    for ((v, q), n) in mesh.vertices.iter_mut().zip(positions).zip(normals) {
        let face = lm.to_face(q);
        v.pos = q.to_array();
        v.normal = n.normalize_or(Vec3::Y).to_array();
        v.uv = [
            face.x.abs().atan2(face.z) / PI * 3.0 + face.y * 1.2,
            face.y * 5.0,
        ];
    }
}

/// Streaks along the strands, tinting the hair color.
fn strand_texture() -> Texture2D {
    let mut rgba = Vec::with_capacity(TEXTURE_SIZE * TEXTURE_SIZE * 4);
    for row in 0..TEXTURE_SIZE {
        let v = row as f32 / TEXTURE_SIZE as f32;
        for col in 0..TEXTURE_SIZE {
            let u = col as f32 / TEXTURE_SIZE as f32;
            // Tiles in `u`; along the strand only slow changes.
            let octave = |count: i32, channel: i32| {
                let x = u * count as f32 + 0.35 * (v * std::f32::consts::TAU).sin();
                let (i, t) = (x.floor() as i32, x - x.floor());
                let t = t * t * (3.0 - 2.0 * t);
                let at = |i: i32| hash(i.rem_euclid(count), channel);
                at(i) * (1.0 - t) + at(i + 1) * t
            };
            let streak = 0.30 * octave(12, 2) + 0.35 * octave(41, 5) + 0.35 * octave(110, 8);
            let level = 0.42 + 0.58 * smoothstep(0.20, 0.80, streak);
            let texel = encode_srgb(level);
            rgba.extend([texel, texel, texel, 255]);
        }
    }
    Texture2D::from_rgba8(TEXTURE_SIZE as u32, TEXTURE_SIZE as u32, rgba)
        .with_wrap(TextureWrap::Repeat)
        .with_anisotropy(4)
}
