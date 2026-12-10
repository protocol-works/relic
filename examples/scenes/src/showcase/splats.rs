//! Procedural Gaussian splat cloud for the [`Showcase`](super::Showcase): a torus knot whose
//! surface is tiled with thin oriented discs, the way a trained capture represents a solid.

use std::f32::consts::TAU;

use relic_core::GaussianSplat;
use relic_core::color::srgb_to_linear;
use relic_core::glam::{Mat3, Quat, Vec3};
use relic_core::math::hash;

/// Direction toward the key light used to pre-shade the splats (they carry baked color only).
const LIGHT: Vec3 = Vec3::new(-0.55, 0.72, 0.42);

/// A saturated linear-RGB color for `turns` around the hue wheel.
fn hue(turns: f32, value: f32) -> [f32; 3] {
    let channel = |offset: f32| {
        let k = (offset + turns * 6.0).rem_euclid(6.0);
        value * (1.0 - k.min(4.0 - k).clamp(0.0, 1.0) * 0.85)
    };
    srgb_to_linear([channel(5.0), channel(3.0), channel(1.0)])
}

/// `color` under a baked diffuse term for a surface facing `normal`.
fn lit(color: [f32; 3], normal: Vec3) -> [f32; 3] {
    let diffuse = 0.22 + 0.78 * normal.dot(LIGHT.normalize()).max(0.0);
    color.map(|c| c * diffuse)
}

/// A `(2, 3)` torus knot of `along × around` surface discs centered on `center`, `size` times
/// the unit knot (which spans about `±1.75` in its plane).
pub(super) fn knot_splats(center: Vec3, size: f32, along: i32, around: i32) -> Vec<GaussianSplat> {
    const TUBE: f32 = 0.27;
    let curve = |t: f32| {
        let r = 2.0 + (3.0 * t).cos();
        Vec3::new(r * (2.0 * t).cos(), r * (2.0 * t).sin(), (3.0 * t).sin()) * 0.58
    };
    let mut splats = Vec::with_capacity((along.max(0) * around.max(0)) as usize);
    for i in 0..along {
        let t = (i as f32 + hash(i, 1) * 0.5) / along as f32 * TAU;
        let h = 1e-3;
        let (before, here, after) = (curve(t - h), curve(t), curve(t + h));
        let tangent = (after - before).normalize();
        let bend = after - 2.0 * here + before;
        let normal = (bend - tangent * bend.dot(tangent)).normalize();
        let binormal = tangent.cross(normal);
        let step = (after - before).length() / (2.0 * h) * TAU / along as f32;

        for j in 0..around {
            let index = i * around + j;
            let phi = (j as f32 + hash(index, 2)) / around as f32 * TAU;
            let out = normal * phi.cos() + binormal * phi.sin();
            // Around the tube, chosen so (tangent, ring, out) is right-handed.
            let ring = normal * phi.sin() - binormal * phi.cos();
            let rotation = Quat::from_mat3(&Mat3::from_cols(tangent, ring, out));
            let scale = Vec3::new(step * 0.8, TUBE * TAU / around as f32 * 0.75, 0.004) * size;
            splats.push(
                GaussianSplat::new(center + (here + out * TUBE) * size, scale, rotation)
                    .with_color(lit(hue(t / TAU * 2.0, 1.0), out))
                    .with_opacity(0.92),
            );
        }
    }
    splats
}
