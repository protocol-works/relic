//! Sheets cut from the body surface: the common base of clothes and scalp hair.

use std::collections::HashMap;

use glam::Vec3;
use relic_core::{MeshData, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial, Vertex};

use crate::skin_weights::{SkinBinding, strongest_four};

/// An open surface that follows part of the body and shares its skin weights.
pub(super) struct Sheet {
    pub(super) points: Vec<SheetPoint>,
    triangles: Vec<[u16; 3]>,
}

/// One vertex of a [`Sheet`].
#[derive(Clone, Copy)]
pub(super) struct SheetPoint {
    /// Where the sheet is.
    pub(super) pos: Vec3,
    /// Where the body is below it.
    pub(super) skin: Vec3,
    /// Outward normal of the body there.
    pub(super) normal: Vec3,
    /// Distance to the edge of the sheet in the units of the coverage function.
    pub(super) inset: f32,
    pub(super) uv: [f32; 2],
    joints: [u16; 4],
    weights: [f32; 4],
}

impl SheetPoint {
    fn between(a: &Self, b: &Self, t: f32) -> Self {
        let mut mix: Vec<(u16, f32)> = Vec::with_capacity(8);
        for (p, share) in [(a, 1.0 - t), (b, t)] {
            for (&bone, &w) in p.joints.iter().zip(&p.weights) {
                match mix.iter_mut().find(|(j, _)| *j == bone) {
                    Some((_, sum)) => *sum += w * share,
                    None => mix.push((bone, w * share)),
                }
            }
        }
        let (joints, weights) = strongest_four(&mut mix);
        Self {
            pos: a.pos.lerp(b.pos, t),
            skin: a.skin.lerp(b.skin, t),
            normal: a.normal.lerp(b.normal, t).normalize_or(a.normal),
            inset: a.inset + (b.inset - a.inset) * t,
            uv: [0, 1].map(|i| a.uv[i] + (b.uv[i] - a.uv[i]) * t),
            joints,
            weights,
        }
    }
}

/// Adds the point where the edge `a..b` is split, once per edge.
fn split(
    points: &mut Vec<SheetPoint>,
    cache: &mut HashMap<(u16, u16), u16>,
    a: u16,
    b: u16,
    t: f32,
) -> Option<u16> {
    let (key, t) = if a < b {
        ((a, b), t)
    } else {
        ((b, a), 1.0 - t)
    };
    if let Some(&at) = cache.get(&key) {
        return Some(at);
    }
    let at = u16::try_from(points.len()).ok()?;
    let point = SheetPoint::between(&points[usize::from(key.0)], &points[usize::from(key.1)], t);
    points.push(point);
    cache.insert(key, at);
    Some(at)
}

impl Sheet {
    /// Cuts out the part of `body` where `coverage` is positive.
    ///
    /// Triangles that cross the edge are clipped exactly along it, so hems come out smooth
    /// whatever the triangulation. `None` if nothing is covered.
    pub(super) fn cut(
        body: &MeshData,
        binding: &SkinBinding,
        coverage: impl Fn(Vec3, usize) -> f32,
    ) -> Option<Self> {
        let inset: Vec<f32> = body
            .vertices
            .iter()
            .enumerate()
            .map(|(i, v)| coverage(Vec3::from_array(v.pos), i))
            .collect();
        let mut points = Vec::new();
        let mut triangles = Vec::new();
        let mut moved: HashMap<u16, u16> = HashMap::new();
        let mut cache = HashMap::new();
        for tri in body.indices.as_chunks::<3>().0 {
            if tri.iter().all(|&i| inset[usize::from(i)] <= 0.0) {
                continue;
            }
            let mut local = [0_u16; 3];
            for (slot, &src) in local.iter_mut().zip(tri) {
                *slot = match moved.get(&src) {
                    Some(&at) => at,
                    None => {
                        let i = usize::from(src);
                        let v = &body.vertices[i];
                        let pos = Vec3::from_array(v.pos);
                        let at = u16::try_from(points.len()).ok()?;
                        points.push(SheetPoint {
                            pos,
                            skin: pos,
                            normal: Vec3::from_array(v.normal),
                            inset: inset[i],
                            uv: v.uv,
                            joints: binding.joints[i],
                            weights: binding.weights[i],
                        });
                        moved.insert(src, at);
                        at
                    }
                };
            }
            // Walk the triangle, keeping covered corners and the crossings between.
            let mut polygon: Vec<u16> = Vec::with_capacity(4);
            for k in 0..3 {
                let (a, b) = (local[k], local[(k + 1) % 3]);
                let (ca, cb) = (points[usize::from(a)].inset, points[usize::from(b)].inset);
                if ca > 0.0 {
                    polygon.push(a);
                }
                if (ca > 0.0) != (cb > 0.0) {
                    polygon.push(split(&mut points, &mut cache, a, b, ca / (ca - cb))?);
                }
            }
            for k in 2..polygon.len() {
                triangles.push([polygon[0], polygon[k - 1], polygon[k]]);
            }
        }
        let mut sheet = Self { points, triangles };
        sheet.drop_unused();
        (!sheet.triangles.is_empty()).then_some(sheet)
    }

    fn drop_unused(&mut self) {
        let mut map = vec![u16::MAX; self.points.len()];
        let mut kept = Vec::with_capacity(self.points.len());
        for i in self.triangles.iter_mut().flatten() {
            let slot = &mut map[usize::from(*i)];
            if *slot == u16::MAX {
                *slot = kept.len() as u16;
                kept.push(self.points[usize::from(*i)]);
            }
            *i = *slot;
        }
        self.points = kept;
    }

    /// Lifts every point off the skin by `clearance` meters.
    pub(super) fn lift(&mut self, clearance: impl Fn(&SheetPoint) -> f32) {
        for p in &mut self.points {
            p.pos = p.skin + p.normal * clearance(p);
        }
    }

    /// Edges that belong to one triangle, directed so that the sheet is on their left.
    fn rim(&self) -> Vec<(u16, u16)> {
        let mut seen: HashMap<(u16, u16), u8> = HashMap::with_capacity(self.triangles.len() * 2);
        let edges = || {
            self.triangles
                .iter()
                .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        };
        for (a, b) in edges() {
            *seen.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
        edges()
            .filter(|&(a, b)| seen[&(a.min(b), a.max(b))] == 1)
            .collect()
    }

    /// Lets the sheet span hollows like stretched cloth: `passes` of averaging, never closer to
    /// the skin than `clearance`.
    pub(super) fn drape(&mut self, passes: u32, clearance: impl Fn(&SheetPoint) -> f32) {
        let n = self.points.len();
        let rim = self.rim();
        let mut on_rim = vec![false; n];
        for &(a, b) in &rim {
            on_rim[usize::from(a)] = true;
            on_rim[usize::from(b)] = true;
        }
        for _ in 0..passes {
            let mut sum = vec![(Vec3::ZERO, 0.0_f32); n];
            let mut link = |a: u16, b: u16| {
                let (a, b) = (usize::from(a), usize::from(b));
                // A hem is only pulled along itself, which keeps it a clean line.
                if on_rim[a] == on_rim[b] || !on_rim[a] {
                    sum[a].0 += self.points[b].pos;
                    sum[a].1 += 1.0;
                }
            };
            for &[a, b, c] in &self.triangles {
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    if !(on_rim[usize::from(a)] && on_rim[usize::from(b)]) {
                        link(a, b);
                        link(b, a);
                    }
                }
            }
            for &(a, b) in &rim {
                link(a, b);
                link(b, a);
            }
            for (p, (total, count)) in self.points.iter_mut().zip(sum) {
                if count == 0.0 {
                    continue;
                }
                p.pos = p.pos.lerp(total / count, 0.5);
                let gap = (p.pos - p.skin).dot(p.normal);
                p.pos += p.normal * (clearance(p) - gap).max(0.0);
            }
        }
    }

    /// Folds the rim inwards by `thickness` meters, which gives the cloth a visible edge.
    pub(super) fn close_rim(&mut self, thickness: f32) {
        let mut inner: HashMap<u16, u16> = HashMap::new();
        for (a, b) in self.rim() {
            let mut tucked = |i: u16| -> Option<u16> {
                if let Some(&at) = inner.get(&i) {
                    return Some(at);
                }
                let at = u16::try_from(self.points.len()).ok()?;
                let mut p = self.points[usize::from(i)];
                p.pos -= p.normal * thickness;
                self.points.push(p);
                inner.insert(i, at);
                Some(at)
            };
            let (Some(ia), Some(ib)) = (tucked(a), tucked(b)) else {
                return;
            };
            self.triangles.extend([[b, a, ia], [b, ia, ib]]);
        }
    }

    /// Finishes the sheet as a skinned mesh with area-weighted normals.
    pub(super) fn into_skinned(
        self,
        name: &str,
        skeleton: &Skeleton,
        material: StandardMaterial,
    ) -> SkinnedMesh {
        let mut normals = vec![Vec3::ZERO; self.points.len()];
        for tri in &self.triangles {
            let [a, b, c] = tri.map(|i| self.points[usize::from(i)].pos);
            let n = (b - a).cross(c - a);
            for &i in tri {
                normals[usize::from(i)] += n;
            }
        }
        let vertices = self
            .points
            .iter()
            .zip(&normals)
            .map(|(p, n)| Vertex::new(p.pos.to_array(), n.normalize_or(p.normal).to_array(), p.uv))
            .collect();
        SkinnedMesh::new(
            MeshData::new(vertices, self.triangles.into_flattened()),
            self.points.iter().map(|p| p.joints).collect::<Vec<_>>(),
            self.points.iter().map(|p| p.weights).collect::<Vec<_>>(),
            skeleton.clone(),
            material,
        )
        .with_name(name)
        .with_skinning_mode(SkinningMode::DualQuaternion)
    }
}
