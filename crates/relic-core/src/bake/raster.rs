//! Lightmap texel coverage: which surface point each texel stands for, and the dilation that
//! fills the texels around a chart.

use glam::{Mat3, Mat4, Vec2, Vec3};

use crate::geometry::MeshData;

/// Distance in texels from a triangle within which a texel still takes a sample from it: a
/// little over half a texel diagonal, so every texel a bilinear read can touch is lit.
const EDGE_REACH: f32 = 0.75;

/// The surface point a lightmap texel is baked at.
#[derive(Clone, Copy)]
pub(super) struct TexelSample {
    pub(super) position: Vec3,
    /// Interpolated shading normal.
    pub(super) normal: Vec3,
    /// Face normal on the side of the shading normal.
    pub(super) geometric_normal: Vec3,
    /// Distance in texels from the texel centre to the triangle (`0.0` inside it).
    distance: f32,
}

/// A mesh's square of the atlas, in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TexelRect {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) size: u32,
}

/// Barycentric weights of the point of triangle `(a, b, c)` nearest to `p`, and its squared
/// distance from `p`. `None` for a triangle without area.
fn closest_barycentric(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> Option<(Vec3, f32)> {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let area = ab.perp_dot(ac);
    if area.abs() <= 1e-12 {
        return None;
    }
    let wb = ap.perp_dot(ac) / area;
    let wc = ab.perp_dot(ap) / area;
    let wa = 1.0 - wb - wc;
    if wa >= 0.0 && wb >= 0.0 && wc >= 0.0 {
        return Some((Vec3::new(wa, wb, wc), 0.0));
    }
    let corners = [a, b, c];
    let mut best = (Vec3::X, f32::INFINITY);
    for start in 0..3 {
        let end = (start + 1) % 3;
        let edge = corners[end] - corners[start];
        let t = ((p - corners[start]).dot(edge) / edge.length_squared().max(1e-20)).clamp(0.0, 1.0);
        let dist2 = (corners[start] + edge * t).distance_squared(p);
        if dist2 < best.1 {
            let mut weights = Vec3::ZERO;
            weights[start] = 1.0 - t;
            weights[end] = t;
            best = (weights, dist2);
        }
    }
    Some(best)
}

/// Records, for every texel of `rect` that `mesh`'s lightmap UVs cover, the world-space point
/// it stands for. `samples` is the whole atlas, `atlas_width` texels wide.
pub(super) fn rasterize(
    mesh: &MeshData,
    world: Mat4,
    rect: TexelRect,
    atlas_width: u32,
    samples: &mut [Option<TexelSample>],
) {
    if rect.size == 0 {
        return;
    }
    let normal_matrix = Mat3::from_mat4(world.inverse()).transpose();
    let size = rect.size as f32;
    let corner = |index: u16| {
        let index = index as usize;
        let vertex = mesh.vertices.get(index)?;
        let uv = Vec2::from(mesh.lightmap_uv(index)) * size;
        Some((
            world.transform_point3(Vec3::from(vertex.pos)),
            normal_matrix * Vec3::from(vertex.normal),
            uv,
        ))
    };
    for triangle in mesh.indices.as_chunks::<3>().0 {
        let (Some(a), Some(b), Some(c)) = (
            corner(triangle[0]),
            corner(triangle[1]),
            corner(triangle[2]),
        ) else {
            continue;
        };
        let face_normal = (b.0 - a.0).cross(c.0 - a.0).normalize_or_zero();
        if face_normal == Vec3::ZERO {
            continue;
        }
        let min = a.2.min(b.2).min(c.2) - Vec2::splat(EDGE_REACH);
        let max = a.2.max(b.2).max(c.2) + Vec2::splat(EDGE_REACH);
        if !(min.is_finite() && max.is_finite()) {
            continue;
        }
        let last = rect.size as i64 - 1;
        let clamp = |v: f32| (v.floor() as i64).clamp(0, last) as u32;
        for y in clamp(min.y)..=clamp(max.y) {
            for x in clamp(min.x)..=clamp(max.x) {
                let centre = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let Some((weights, dist2)) = closest_barycentric(centre, a.2, b.2, c.2) else {
                    continue;
                };
                let distance = dist2.sqrt();
                if distance > EDGE_REACH {
                    continue;
                }
                let slot = ((rect.y + y) * atlas_width + rect.x + x) as usize;
                let Some(sample) = samples.get_mut(slot) else {
                    continue;
                };
                if sample.is_some_and(|existing| existing.distance <= distance) {
                    continue;
                }
                let shading = (a.1 * weights.x + b.1 * weights.y + c.1 * weights.z)
                    .try_normalize()
                    .unwrap_or(face_normal);
                let geometric_normal = if face_normal.dot(shading) < 0.0 {
                    -face_normal
                } else {
                    face_normal
                };
                *sample = Some(TexelSample {
                    position: a.0 * weights.x + b.0 * weights.y + c.0 * weights.z,
                    normal: shading,
                    geometric_normal,
                    distance,
                });
            }
        }
    }
}

/// Grows the valid texels outward by `passes` texels: each pass gives every invalid texel that
/// touches valid ones their average, so bilinear reads at a chart's edge blend with light
/// instead of with black.
pub(super) fn dilate(
    texels: &mut [Vec3],
    valid: &mut [bool],
    width: u32,
    height: u32,
    passes: u32,
) {
    let (w, h) = (width as i64, height as i64);
    for _ in 0..passes {
        let mut filled: Vec<(usize, Vec3)> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let slot = (y * w + x) as usize;
                if valid[slot] {
                    continue;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for (dx, dy) in [
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    (-1, 0),
                    (1, 0),
                    (-1, 1),
                    (0, 1),
                    (1, 1),
                ] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    let neighbour = (ny * w + nx) as usize;
                    if valid[neighbour] {
                        sum += texels[neighbour];
                        count += 1.0;
                    }
                }
                if count > 0.0 {
                    filled.push((slot, sum / count));
                }
            }
        }
        if filled.is_empty() {
            break;
        }
        for (slot, value) in filled {
            texels[slot] = value;
            valid[slot] = true;
        }
    }
}
