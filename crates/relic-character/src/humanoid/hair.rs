//! Scalp hair, brows and lashes, built from cards: thin strips that each carry a lock of strands
//! in the alpha channel of a shared atlas (Koster et al., *Real-Time Rendering of Human Hair Using
//! Programmable Graphics Hardware*, 2004, and the practice of game characters since).

mod atlas;
mod groom;
mod lashes;

use glam::Vec3;
use relic_core::color::mix_rgb;
use relic_core::math::smoothstep;
use relic_core::{MeshData, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial, Vertex};

use super::landmarks::Landmarks;
use super::params::{HairStyle, HumanoidBodyParams};
use super::rig::B_HEAD;
use crate::character::{SurfaceMaps, hex_to_linear};
use crate::parallel::for_each_chunk;
use crate::sdf::SdfField;

/// Hair color after graying with age, as sRGB hex.
pub(super) fn grayed(p: &HumanoidBodyParams) -> u32 {
    let gray = 0.92 * smoothstep(38.0, 78.0, p.age);
    let mix = |shift: u32, silver: f32| {
        let c = ((p.hair_hex >> shift) & 0xff) as f32;
        ((c + (silver - c) * gray).clamp(0.0, 255.0) as u32) << shift
    };
    mix(16, 196.0) | mix(8, 193.0) | mix(0, 188.0)
}

/// Builds the scalp hair with its strand atlas. `None` if the style is only roots in the skin.
pub(super) fn build_hair(
    p: &HumanoidBodyParams,
    lm: &Landmarks,
    skeleton: &Skeleton,
) -> Option<(SkinnedMesh, SurfaceMaps)> {
    if matches!(p.hair, HairStyle::Bald | HairStyle::Buzz) {
        return None;
    }
    let mut cards = Cards::default();
    for lock in groom::grow(p, lm) {
        cards.add(&lock);
    }
    let mut hair = cards.into_mesh("humanoid_hair", skeleton, hair_material(grayed(p)))?;
    hair.cast_shadow = true;
    Some((hair, SurfaceMaps::from_color(atlas::strands())))
}

/// Builds the hairs of the brows and the eyelashes on the sculpted `field`.
pub(super) fn build_lashes(
    p: &HumanoidBodyParams,
    lm: &Landmarks,
    field: &SdfField,
    skeleton: &Skeleton,
) -> Option<(SkinnedMesh, SurfaceMaps)> {
    let mut cards = Cards::default();
    for lock in lashes::grow(lm, field) {
        cards.add(&lock);
    }
    // Brows stay darker than the hair of the head.
    let color = mix_rgb(hex_to_linear(grayed(p)), [0.0; 3], 0.04);
    let mut material = hair_material(0xffffff);
    material.color = color;
    material.sheen = 0.0;
    let mut lashes = cards.into_mesh("humanoid_lashes", skeleton, material)?;
    // Shadows ignore the cutout, so that these cards would cast solid ones onto the eyes.
    lashes.cast_shadow = false;
    Some((lashes, SurfaceMaps::from_color(atlas::lashes())))
}

fn hair_material(hex: u32) -> StandardMaterial {
    let mut material = StandardMaterial::from_hex(hex)
        .with_roughness(0.52)
        .with_metallic(0.0)
        .with_rim(0.0)
        .with_ior(1.45)
        .with_alpha_cutoff(0.42)
        .with_alpha_to_coverage(true)
        .with_cutout_mip_coverage(true);
    material.double_sided = true;
    material.anisotropy = 0.60;
    material.sheen = 0.08;
    material.sheen_roughness = 0.45;
    material.sheen_color = mix_rgb(hex_to_linear(hex), [1.0, 0.92, 0.82], 0.15);
    material
}

/// Applies `step` to `x` `times` times over.
///
/// Stops as soon as the outcome is certain, which marching onto a surface reaches long before a
/// safe number of steps: when nothing changes anymore, or when rounding makes `x` alternate
/// between two values.
fn repeat(times: usize, mut x: f32, step: impl Fn(f32) -> f32) -> f32 {
    let mut before = x;
    for left in (0..times).rev() {
        let next = step(x);
        if next.to_bits() == x.to_bits() {
            return next;
        }
        if next.to_bits() == before.to_bits() {
            return if left % 2 == 0 { next } else { x };
        }
        (before, x) = (x, next);
    }
    x
}

/// The locks that `grow` returns for the roots `0..count`, in that order.
fn grow_each(count: usize, grow: impl Fn(usize) -> Option<Lock> + Sync) -> Vec<Lock> {
    /// Roots that one thread grows at a time.
    const PATCH: usize = 32;
    let mut locks = Vec::new();
    locks.resize_with(count, || None);
    for_each_chunk(&mut locks, PATCH, |patch, locks| {
        for (i, lock) in locks.iter_mut().enumerate() {
            *lock = grow(patch * PATCH + i);
        }
    });
    locks.into_iter().flatten().collect()
}

/// One point along a [`Lock`].
#[derive(Clone, Copy)]
struct LockPoint {
    position: Vec3,
    /// Direction the card faces.
    normal: Vec3,
    width: f32,
}

/// A strip of strands from root to tip.
struct Lock {
    points: Vec<LockPoint>,
    /// Horizontal range of the atlas.
    tile: [f32; 2],
}

/// Collects locks as strips of two triangles per segment.
#[derive(Default)]
struct Cards {
    vertices: Vec<Vertex>,
    indices: Vec<u16>,
}

impl Cards {
    fn add(&mut self, lock: &Lock) {
        let points = &lock.points;
        let count = points.len();
        let Ok(base) = u16::try_from(self.vertices.len()) else {
            return;
        };
        if count < 2 || self.vertices.len() + 2 * count > usize::from(u16::MAX) {
            return;
        }
        let total: f32 = points
            .windows(2)
            .map(|p| p[0].position.distance(p[1].position))
            .sum();
        let mut run = 0.0;
        for (i, point) in points.iter().enumerate() {
            let ahead = points[(i + 1).min(count - 1)].position;
            let behind = points[i.saturating_sub(1)].position;
            let along = (ahead - behind).normalize_or(Vec3::NEG_Y);
            let across = point.normal.cross(along).normalize_or(Vec3::X);
            if i > 0 {
                run += point.position.distance(behind);
            }
            let v = run / total.max(1e-6);
            for (side, u) in [(-1.0, lock.tile[0]), (1.0, lock.tile[1])] {
                // Bent normals shade the strip as a rounded lock.
                let normal = (point.normal + across * (0.24 * side)).normalize_or(Vec3::Y);
                let position = point.position + across * (0.5 * side * point.width);
                self.vertices
                    .push(Vertex::new(position.to_array(), normal.to_array(), [u, v]));
            }
        }
        for i in 0..(count - 1) as u16 {
            let a = base + 2 * i;
            self.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }

    fn into_mesh(
        self,
        name: &str,
        skeleton: &Skeleton,
        material: StandardMaterial,
    ) -> Option<SkinnedMesh> {
        if self.indices.is_empty() {
            return None;
        }
        let count = self.vertices.len();
        let mesh = SkinnedMesh::new(
            MeshData::new(self.vertices, self.indices),
            vec![[B_HEAD as u16; 4]; count],
            vec![[1.0, 0.0, 0.0, 0.0]; count],
            skeleton.clone(),
            material,
        )
        .with_name(name)
        .with_skinning_mode(SkinningMode::DualQuaternion);
        Some(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeating_stops_early_only_where_the_outcome_is_certain() {
        // Converges, settles into a pair of values, and never settles.
        let steps: [fn(f32) -> f32; 4] = [
            |x| x - 0.9 * (x - 0.3),
            |x| if x > 0.5 { 0.25 } else { 0.75 },
            |x| 3.7 * x * (1.0 - x),
            |x| x - 0.013,
        ];
        for step in steps {
            for times in 0..40 {
                let direct = (0..times).fold(0.16, |x, _| step(x));
                assert_eq!(repeat(times, 0.16, step).to_bits(), direct.to_bits());
            }
        }
    }
}
