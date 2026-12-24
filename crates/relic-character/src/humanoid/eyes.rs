//! Eyeballs with a corneal bulge and a painted iris, one bone each.

use std::f32::consts::{PI, TAU};

use glam::{Mat4, Vec3};
use relic_core::math::{hash, smoothstep};
use relic_core::{MeshData, Skeleton, SkinnedMesh, StandardMaterial, Texture2D, Vertex};

use super::landmarks::Landmarks;
use super::rig::B_EYE;
use super::skin::noise;
use crate::character::merge_rigid_skinned_parts;

/// Radius of the iris over that of the eyeball.
const IRIS: f32 = 0.49;
const PUPIL: f32 = 0.17;
const TEXTURE_SIZE: u32 = 256;

pub(super) fn build_eyes(lm: &Landmarks, skeleton: &Skeleton) -> Option<SkinnedMesh> {
    let ball = eyeball();
    let parts: Vec<_> = lm
        .eyes
        .iter()
        .zip(B_EYE)
        .filter_map(|(center, bone)| {
            Some((
                ball.clone(),
                u16::try_from(bone).ok()?,
                Mat4::from_translation(*center) * Mat4::from_scale(Vec3::splat(lm.eye_radius)),
            ))
        })
        .collect();
    let mut material = StandardMaterial::from_hex(0xffffff).with_roughness(0.22);
    // The wet cornea is what makes an eye look alive: a sharp highlight over a dull sclera.
    material.clearcoat = 1.0;
    material.clearcoat_roughness = 0.03;
    merge_rigid_skinned_parts("humanoid_eyes", &parts, skeleton.clone(), material)
}

/// Unit eyeball looking along `+Z`, textured by a frontal projection.
fn eyeball() -> MeshData {
    const RINGS: u16 = 20;
    const SEGMENTS: u16 = 32;
    let mut vertices = vec![];
    let mut indices = vec![];
    for ring in 0..=RINGS {
        let polar = PI * f32::from(ring) / f32::from(RINGS);
        for seg in 0..=SEGMENTS {
            let around = TAU * f32::from(seg) / f32::from(SEGMENTS);
            let n = Vec3::new(
                polar.sin() * around.cos(),
                polar.sin() * around.sin(),
                polar.cos(),
            );
            let across = polar.sin();
            let front = n.z > 0.0;
            let bulge = if front {
                0.075 * (1.0 - smoothstep(0.0, IRIS * 1.15, across))
            } else {
                0.0
            };
            let uv = if front {
                [0.5 + 0.5 * n.x, 0.5 - 0.5 * n.y]
            } else {
                [0.0, 0.0]
            };
            vertices.push(Vertex::new(
                (n * (1.0 + bulge)).to_array(),
                n.to_array(),
                uv,
            ));
        }
    }
    let row = SEGMENTS + 1;
    for ring in 0..RINGS {
        for seg in 0..SEGMENTS {
            let a = ring * row + seg;
            let b = a + row;
            if ring > 0 {
                indices.extend([a, b, a + 1]);
            }
            if ring + 1 < RINGS {
                indices.extend([a + 1, b, b + 1]);
            }
        }
    }
    MeshData::new(vertices, indices)
}

/// Sclera, limbal ring, fibrous iris and pupil for the frontal projection of [`eyeball`].
pub(super) fn eye_texture(iris: [f32; 3]) -> Texture2D {
    let mut rgba = Vec::with_capacity((TEXTURE_SIZE * TEXTURE_SIZE * 4) as usize);
    for y in 0..TEXTURE_SIZE {
        for x in 0..TEXTURE_SIZE {
            let to_unit = |v: u32| (v as f32 + 0.5) / TEXTURE_SIZE as f32 * 2.0 - 1.0;
            let (px, py) = (to_unit(x), to_unit(y));
            let r = (px * px + py * py).sqrt();
            let angle = py.atan2(px) / TAU + 0.5;

            // Whites are never white: they warm and redden towards the corners.
            let edge = smoothstep(0.45, 1.0, r);
            let mut sclera = [0.74 - 0.08 * edge, 0.68 - 0.19 * edge, 0.64 - 0.20 * edge];
            // Veins run in from the corners and fade before the iris.
            let wander = 0.10 * noise(Vec3::new(px * 9.0, py * 9.0, 1.0));
            let across = noise(Vec3::new(px * 3.0, (py + wander) * 26.0, 2.0));
            let vein = smoothstep(0.075, 0.0, (across - 0.5).abs()) * smoothstep(0.55, 0.95, r);
            sclera[1] *= 1.0 - 0.32 * vein;
            sclera[2] *= 1.0 - 0.32 * vein;
            // Radial fibers, two octaves around the pupil.
            let fiber = |count: f32, channel: i32| {
                let f = angle * count;
                let (i, t) = (f.floor() as i32, f.fract());
                let wrap = count as i32;
                let (a, b) = (hash(i % wrap, channel), hash((i + 1) % wrap, channel));
                a + (b - a) * t * t * (3.0 - 2.0 * t)
            };
            let fibers = 0.55 * fiber(48.0, 3) + 0.45 * fiber(19.0, 5);
            let depth = ((r - PUPIL) / (IRIS - PUPIL)).clamp(0.0, 1.0);
            // Lighter around the pupil, dark at the limbus.
            let light = (0.62 + 0.75 * fibers)
                * (1.15 - 0.35 * depth)
                * (1.0 - 0.72 * smoothstep(0.78, 1.0, depth));
            let warm = (1.0 - depth).powi(2) * 0.35;
            let iris_color = [
                iris[0] * light + warm * 0.10,
                iris[1] * light + warm * 0.055,
                iris[2] * light,
            ];
            let in_iris = 1.0 - smoothstep(IRIS - 0.025, IRIS + 0.030, r);
            let in_pupil = 1.0 - smoothstep(PUPIL - 0.02, PUPIL + 0.02, r);
            // The upper lid and its lashes shade the ball below them.
            let shade =
                1.0 - 0.62 * smoothstep(-0.02, -0.42, py) - 0.22 * smoothstep(0.30, 0.55, py);
            for c in 0..3 {
                let v = sclera[c] + (iris_color[c] - sclera[c]) * in_iris;
                let v = (v * (1.0 - in_pupil) + 0.004 * in_pupil) * shade;
                rgba.push(encode_srgb(v));
            }
            rgba.push(255);
        }
    }
    Texture2D::from_rgba8(TEXTURE_SIZE, TEXTURE_SIZE, rgba)
}

/// Encodes a linear channel as an 8-bit sRGB texel.
pub(super) fn encode_srgb(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}
