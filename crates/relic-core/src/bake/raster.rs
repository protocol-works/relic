//! Lightmap texel coverage: which part of the surface each texel stands for, and the dilation
//! that fills the texels around a chart.

use glam::{Mat3, Mat4, Vec2, Vec3};

use crate::geometry::MeshData;

use super::trace::SurfacePoint;

/// Distance in texels from a triangle within which a texel still takes a sample from it: a
/// little over half a texel diagonal, so every triangle that overlaps a texel is found, and
/// every texel a bilinear read can touch is lit.
const EDGE_REACH: f32 = 0.75;

/// Most triangles a texel keeps for placing the points of its footprint: the nearest ones.
const TEXEL_TRIANGLES: usize = 4;

/// Marks an unused slot of [`TexelSample::triangles`].
const NO_TRIANGLE: u32 = u32::MAX;

/// A receiver's triangle, placed in the atlas.
#[derive(Clone, Copy)]
pub(super) struct AtlasTriangle {
    /// Corners in atlas texels.
    texels: [Vec2; 3],
    /// Corners in world space.
    positions: [Vec3; 3],
    /// Shading normals at the corners, in world space.
    normals: [Vec3; 3],
    /// Unit face normal in world space.
    face_normal: Vec3,
}

impl AtlasTriangle {
    /// The point of the triangle with barycentric `weights`.
    fn point(&self, weights: Vec3) -> SurfacePoint {
        let blend = |corners: &[Vec3; 3]| {
            corners[0] * weights.x + corners[1] * weights.y + corners[2] * weights.z
        };
        let normal = blend(&self.normals)
            .try_normalize()
            .unwrap_or(self.face_normal);
        let geometric_normal = if self.face_normal.dot(normal) < 0.0 {
            -self.face_normal
        } else {
            self.face_normal
        };
        SurfacePoint {
            position: blend(&self.positions),
            normal,
            geometric_normal,
        }
    }

    /// Barycentric weights of the point of the triangle nearest to the atlas point `texel`,
    /// and its squared distance in texels.
    fn closest(&self, texel: Vec2) -> Option<(Vec3, f32)> {
        let [a, b, c] = self.texels;
        closest_barycentric(texel, a, b, c)
    }
}

/// The part of the surface a lightmap texel is baked over.
#[derive(Clone, Copy)]
pub(super) struct TexelSample {
    /// The surface point nearest the texel centre.
    pub(super) centre: SurfacePoint,
    /// Indices into the atlas triangles of the triangles nearest the texel centre, nearest
    /// first; unused slots hold [`NO_TRIANGLE`].
    triangles: [u32; TEXEL_TRIANGLES],
    /// Distance in texels from the texel centre to each of [`Self::triangles`] (`0.0` inside).
    distances: [f32; TEXEL_TRIANGLES],
}

impl TexelSample {
    /// The point of the surface that `offset` (`0.0..1.0` across the texel on each axis) of the
    /// texel whose lower corner is `corner` stands for: on the triangle that covers it, or the
    /// nearest point of the nearest triangle where none does.
    pub(super) fn point(
        &self,
        triangles: &[AtlasTriangle],
        corner: Vec2,
        offset: Vec2,
    ) -> SurfacePoint {
        let texel = corner + offset;
        let mut nearest: Option<(f32, &AtlasTriangle, Vec3)> = None;
        for &index in &self.triangles {
            let Some(triangle) = triangles.get(index as usize) else {
                break;
            };
            let Some((weights, dist2)) = triangle.closest(texel) else {
                continue;
            };
            if dist2 <= 0.0 {
                return triangle.point(weights);
            }
            if nearest.is_none_or(|(best, ..)| dist2 < best) {
                nearest = Some((dist2, triangle, weights));
            }
        }
        nearest.map_or(self.centre, |(_, triangle, weights)| {
            triangle.point(weights)
        })
    }

    /// Records that `triangle` lies `distance` texels from the texel centre, keeping the
    /// nearest [`TEXEL_TRIANGLES`]. Returns whether it became the nearest of all.
    fn insert(&mut self, triangle: u32, distance: f32) -> bool {
        // After any triangle at the same distance, so the first one met keeps its place.
        let Some(slot) = (0..TEXEL_TRIANGLES)
            .find(|&slot| self.triangles[slot] == NO_TRIANGLE || self.distances[slot] > distance)
        else {
            return false;
        };
        self.triangles
            .copy_within(slot..TEXEL_TRIANGLES - 1, slot + 1);
        self.distances
            .copy_within(slot..TEXEL_TRIANGLES - 1, slot + 1);
        self.triangles[slot] = triangle;
        self.distances[slot] = distance;
        slot == 0
    }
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

/// Records, for every texel of `rect` that `mesh`'s lightmap UVs cover, the part of the surface
/// it stands for. `samples` is the whole atlas, `atlas_width` texels wide, and the mesh's
/// triangles are appended to `triangles`, which the samples refer to.
pub(super) fn rasterize(
    mesh: &MeshData,
    world: Mat4,
    rect: TexelRect,
    atlas_width: u32,
    samples: &mut [Option<TexelSample>],
    triangles: &mut Vec<AtlasTriangle>,
) {
    if rect.size == 0 {
        return;
    }
    let normal_matrix = Mat3::from_mat4(world.inverse()).transpose();
    let size = rect.size as f32;
    let origin = Vec2::new(rect.x as f32, rect.y as f32);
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
        let Ok(index) = u32::try_from(triangles.len()) else {
            return;
        };
        let placed = AtlasTriangle {
            texels: [a.2, b.2, c.2].map(|uv| uv + origin),
            positions: [a.0, b.0, c.0],
            normals: [a.1, b.1, c.1],
            face_normal,
        };
        let mut used = false;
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
                used = true;
                let sample = sample.get_or_insert(TexelSample {
                    centre: placed.point(weights),
                    triangles: [NO_TRIANGLE; TEXEL_TRIANGLES],
                    distances: [f32::INFINITY; TEXEL_TRIANGLES],
                });
                if sample.insert(index, distance) {
                    sample.centre = placed.point(weights);
                }
            }
        }
        if used {
            triangles.push(placed);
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
    const OFFSETS: [(i64, i64); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];
    let (w, h) = (width as i64, height as i64);
    if passes == 0 || w <= 0 || h <= 0 {
        return;
    }

    let sample_ring = |x: i64, y: i64, texels: &[Vec3], valid: &[bool]| -> Option<Vec3> {
        let (mut sum, mut count) = (Vec3::ZERO, 0.0_f32);
        for (dx, dy) in OFFSETS {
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
        (count > 0.0).then(|| sum / count)
    };

    let mut filled: Vec<(usize, Vec3)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let slot = (y * w + x) as usize;
            if !valid[slot]
                && let Some(avg) = sample_ring(x, y, texels, valid)
            {
                filled.push((slot, avg));
            }
        }
    }
    if filled.is_empty() {
        return;
    }
    for &(slot, value) in &filled {
        texels[slot] = value;
        valid[slot] = true;
    }
    if passes == 1 {
        return;
    }

    let total = (w * h) as usize;
    let mut queued = vec![false; total];
    let mut frontier = Vec::with_capacity(filled.len() * 2);
    let mut next_frontier = Vec::new();

    for &(slot, _) in &filled {
        let (x, y) = ((slot as i64) % w, (slot as i64) / w);
        for (dx, dy) in OFFSETS {
            let (nx, ny) = (x + dx, y + dy);
            if nx >= 0 && ny >= 0 && nx < w && ny < h {
                let nslot = (ny * w + nx) as usize;
                if !valid[nslot] && !queued[nslot] {
                    queued[nslot] = true;
                    frontier.push(nslot);
                }
            }
        }
    }

    for _ in 1..passes {
        if frontier.is_empty() {
            break;
        }
        filled.clear();
        for &slot in &frontier {
            queued[slot] = false;
            if valid[slot] {
                continue;
            }
            let (x, y) = ((slot as i64) % w, (slot as i64) / w);
            if let Some(avg) = sample_ring(x, y, texels, valid) {
                filled.push((slot, avg));
            }
        }
        if filled.is_empty() {
            break;
        }
        next_frontier.clear();
        for &(slot, value) in &filled {
            texels[slot] = value;
            valid[slot] = true;
        }
        for &(slot, _) in &filled {
            let (x, y) = ((slot as i64) % w, (slot as i64) / w);
            for (dx, dy) in OFFSETS {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let nslot = (ny * w + nx) as usize;
                    if !valid[nslot] && !queued[nslot] {
                        queued[nslot] = true;
                        next_frontier.push(nslot);
                    }
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
}
