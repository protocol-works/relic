//! Sheets cut from the body surface: the common base of clothes and scalp hair.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use glam::Vec3;
use relic_core::{MeshData, Skeleton, SkinnedMesh, SkinningMode, StandardMaterial, Vertex};

use crate::skin_weights::{SkinBinding, strongest_four};

/// Map from small indices of points, or tuples of them.
pub(super) type PointMap<K, V> = HashMap<K, V, BuildHasherDefault<IndexHasher>>;

/// An empty [`PointMap`] with room for `capacity` entries.
pub(super) fn point_map<K, V>(capacity: usize) -> PointMap<K, V> {
    HashMap::with_capacity_and_hasher(capacity, BuildHasherDefault::default())
}

/// Multiplicative hash of a few integers. The default hasher guards against keys that were chosen
/// to collide, which would cost more here than all else about a lookup.
#[derive(Default)]
pub(super) struct IndexHasher(u64);

impl Hasher for IndexHasher {
    fn finish(&self) -> u64 {
        // The map takes the bucket from the low bits, but a product mixes best into the high ones.
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(byte.into());
        }
    }

    fn write_u16(&mut self, i: u16) {
        self.write_u64(i.into());
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// An open surface that follows part of the body and shares its skin weights.
pub(super) struct Sheet {
    pub(super) points: Vec<SheetPoint>,
    pub(super) triangles: Vec<[u16; 3]>,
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
    /// Map coordinates of its own, for stitching that lies on the sheet.
    pub(super) uv: Option<[f32; 2]>,
    joints: [u16; 4],
    weights: [f32; 4],
}

impl SheetPoint {
    fn between(a: &Self, b: &Self, t: f32) -> Self {
        let mut mix = [(0_u16, 0.0_f32); 8];
        let mut len = 0_usize;
        for (p, share) in [(a, 1.0 - t), (b, t)] {
            for (&bone, &w) in p.joints.iter().zip(&p.weights) {
                if let Some((_, sum)) = mix[..len].iter_mut().find(|(j, _)| *j == bone) {
                    *sum += w * share;
                } else {
                    mix[len] = (bone, w * share);
                    len += 1;
                }
            }
        }
        let (joints, weights) = strongest_four(&mut mix[..len]);
        Self {
            pos: a.pos.lerp(b.pos, t),
            skin: a.skin.lerp(b.skin, t),
            normal: a.normal.lerp(b.normal, t).normalize_or(a.normal),
            inset: a.inset + (b.inset - a.inset) * t,
            uv: None,
            joints,
            weights,
        }
    }
}

/// Triangles of a [`Sheet`] sorted into level slabs, so that a ray only meets those at its height.
pub(super) struct Slabs {
    low: f32,
    slabs: Vec<Vec<u32>>,
}

impl Slabs {
    const HEIGHT: f32 = 0.010;

    pub(super) fn new(sheet: &Sheet) -> Self {
        let low = sheet
            .points
            .iter()
            .fold(f32::INFINITY, |low, p| low.min(p.pos.y));
        let mut out = Self {
            low,
            slabs: Vec::new(),
        };
        for (i, tri) in sheet.triangles.iter().enumerate() {
            let y = tri.map(|k| sheet.points[usize::from(k)].pos.y);
            let (lo, hi) = (y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]));
            let (first, last) = (out.slab(lo), out.slab(hi));
            if out.slabs.len() <= last {
                out.slabs.resize_with(last + 1, Vec::new);
            }
            for slab in &mut out.slabs[first..=last] {
                slab.push(i as u32);
            }
        }
        out
    }

    fn slab(&self, y: f32) -> usize {
        ((y - self.low) / Self::HEIGHT).max(0.0) as usize
    }

    /// Triangles that reach into the heights `lo..=hi`; tall ones may come up more than once.
    fn between(&self, lo: f32, hi: f32) -> impl Iterator<Item = &u32> {
        let end = (self.slab(hi) + 1).min(self.slabs.len());
        self.slabs[self.slab(lo).min(end)..end].iter().flatten()
    }
}

/// Adds the point where the edge `a..b` is split, once per edge.
fn split(
    points: &mut Vec<SheetPoint>,
    cache: &mut PointMap<(u16, u16), u16>,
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
        let mut moved: PointMap<u16, u16> = point_map(body.vertices.len());
        let mut cache = point_map(0);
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
                            uv: None,
                            joints: binding.joints[i],
                            weights: binding.weights[i],
                        });
                        moved.insert(src, at);
                        at
                    }
                };
            }
            // Walk the triangle, keeping covered corners and the crossings between.
            let mut polygon = [0_u16; 6];
            let mut poly_len = 0_usize;
            for k in 0..3 {
                let (a, b) = (local[k], local[(k + 1) % 3]);
                let (ca, cb) = (points[usize::from(a)].inset, points[usize::from(b)].inset);
                if ca > 0.0 {
                    polygon[poly_len] = a;
                    poly_len += 1;
                }
                if (ca > 0.0) != (cb > 0.0) {
                    polygon[poly_len] = split(&mut points, &mut cache, a, b, ca / (ca - cb))?;
                    poly_len += 1;
                }
            }
            for k in 2..poly_len {
                triangles.push([polygon[0], polygon[k - 1], polygon[k]]);
            }
        }
        let mut sheet = Self { points, triangles };
        sheet.drop_unused();
        (!sheet.triangles.is_empty()).then_some(sheet)
    }

    /// Splits every triangle into four.
    pub(super) fn refine(&mut self) {
        let mut cache = point_map(self.triangles.len() * 2);
        let mut fine = Vec::with_capacity(self.triangles.len() * 4);
        let mut points = self.points.clone();
        for &[a, b, c] in &self.triangles {
            let mut middle = |a, b| split(&mut points, &mut cache, a, b, 0.5);
            let (Some(ab), Some(bc), Some(ca)) = (middle(a, b), middle(b, c), middle(c, a)) else {
                return;
            };
            fine.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        }
        self.points = points;
        self.triangles = fine;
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
        let mut seen: PointMap<(u16, u16), u8> = point_map(self.triangles.len() * 2);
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
        let mut sum = vec![(Vec3::ZERO, 0.0_f32); n];
        for _ in 0..passes {
            sum.fill((Vec3::ZERO, 0.0));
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
            for (p, &(total, count)) in self.points.iter_mut().zip(&sum) {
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
        let mut inner: PointMap<u16, u16> = point_map(0);
        for (a, b) in self.rim() {
            let mut tucked = |i: u16| -> Option<u16> {
                if let Some(&at) = inner.get(&i) {
                    return Some(at);
                }
                let at = u16::try_from(self.points.len()).ok()?;
                let mut p = self.points[usize::from(i)];
                p.pos -= p.normal * thickness;
                p.inset = -thickness;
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

    /// Splits the triangles along the line `width` meters inside the edge.
    pub(super) fn crease(&mut self, width: f32) {
        let mut cache = point_map(0);
        let mut out = Vec::with_capacity(self.triangles.len() * 5 / 4);
        let mut points = self.points.clone();
        for &tri in &self.triangles {
            let over = tri.map(|i| points[usize::from(i)].inset - width);
            // The corner that lies alone on its side of the line.
            let alone = (0..3).find(|&k| {
                let (a, b, c) = (over[k], over[(k + 1) % 3], over[(k + 2) % 3]);
                a * b < 0.0 && a * c < 0.0
            });
            let Some(k) = alone else {
                out.push(tri);
                continue;
            };
            let [a, b, c] = [tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]];
            let [oa, ob, oc] = [over[k], over[(k + 1) % 3], over[(k + 2) % 3]];
            let ab = split(&mut points, &mut cache, a, b, oa / (oa - ob));
            let ac = split(&mut points, &mut cache, a, c, oa / (oa - oc));
            let (Some(ab), Some(ac)) = (ab, ac) else {
                return;
            };
            out.extend([[a, ab, ac], [ab, b, c], [ab, c, ac]]);
        }
        self.points = points;
        self.triangles = out;
    }

    /// The outermost point of the sheet on the ray from `from` towards `to`.
    fn hit(&self, slabs: &Slabs, from: Vec3, to: Vec3) -> Option<SheetPoint> {
        let dir = to - from;
        let mut best: Option<(f32, SheetPoint)> = None;
        for &tri in slabs.between(from.y.min(to.y), from.y.max(to.y)) {
            let corners = self.triangles[tri as usize].map(|i| &self.points[usize::from(i)]);
            let [a, b, c] = corners.map(|p| p.pos);
            let (ab, ac) = (b - a, c - a);
            let h = dir.cross(ac);
            let det = ab.dot(h);
            if det.abs() < 1e-14 {
                continue;
            }
            let rel = from - a;
            let v = rel.dot(h) / det;
            let q = rel.cross(ab);
            let w = dir.dot(q) / det;
            let t = ac.dot(q) / det;
            let nearer = best.as_ref().is_none_or(|(d, _)| t < *d);
            if v < 0.0 || w < 0.0 || v + w > 1.0 || !(0.0..=1.0).contains(&t) || !nearer {
                continue;
            }
            let side = SheetPoint::between(corners[1], corners[2], w / (v + w).max(1e-9));
            best = Some((t, SheetPoint::between(corners[0], &side, v + w)));
        }
        best.map(|(_, p)| p)
    }

    /// Lays a seam of `width` meters on the sheet, where rays from outside meet it.
    ///
    /// The seam runs along `u` of the map, `tile` meters per repeat, and spans `band` of `v`.
    ///
    /// `slabs` are those of the cloth before the first seam, which keeps seams off each other.
    pub(super) fn stitch(
        &mut self,
        slabs: &Slabs,
        rays: &[(Vec3, Vec3)],
        width: f32,
        tile: f32,
        band: [f32; 2],
    ) {
        const LIFT: f32 = 0.0007;
        let path: Vec<SheetPoint> = rays
            .iter()
            .filter_map(|&(a, b)| self.hit(slabs, a, b))
            .collect();
        let Ok(base) = u16::try_from(self.points.len()) else {
            return;
        };
        if path.len() < 2 || self.points.len() + 2 * path.len() > usize::from(u16::MAX) {
            return;
        }
        let mut run = 0.0;
        for (i, p) in path.iter().enumerate() {
            let ahead = path[(i + 1).min(path.len() - 1)].pos;
            let behind = path[i.saturating_sub(1)].pos;
            if i > 0 {
                run += p.pos.distance(behind);
            }
            let along = (ahead - behind).normalize_or(Vec3::NEG_Y);
            let across = p.normal.cross(along).normalize_or(Vec3::X);
            for (side, v) in [(-0.5, band[0]), (0.5, band[1])] {
                let mut p = *p;
                p.pos += p.normal * LIFT + across * (side * width);
                p.inset = 0.0;
                p.uv = Some([run / tile, v]);
                self.points.push(p);
            }
        }
        for i in 0..(path.len() - 1) as u16 {
            let a = base + 2 * i;
            self.triangles
                .extend([[a, a + 2, a + 1], [a + 1, a + 2, a + 3]]);
        }
    }

    /// Finishes the sheet as one skinned mesh per `(name, material)`.
    ///
    /// `chart` assigns a triangle, given by its middle, to one of these parts and to a chart, and
    /// `uv` maps the points of a chart. Charts do not share vertices, so nothing is stretched
    /// between them; the normals are area-weighted over the whole sheet.
    pub(super) fn into_skinned(
        self,
        parts: Vec<(&'static str, StandardMaterial)>,
        skeleton: &Skeleton,
        chart: impl Fn(Vec3, f32) -> (usize, usize),
        uv: impl Fn(usize, usize, &SheetPoint) -> [f32; 2],
    ) -> Vec<SkinnedMesh> {
        let mut normals = vec![Vec3::ZERO; self.points.len()];
        for tri in &self.triangles {
            let [a, b, c] = tri.map(|i| self.points[usize::from(i)].pos);
            let n = (b - a).cross(c - a);
            for &i in tri {
                normals[usize::from(i)] += n;
            }
        }
        let mut meshes: Vec<_> = parts
            .iter()
            .map(|_| (vec![], vec![], vec![], vec![]))
            .collect();
        let mut placed: PointMap<(u16, usize, usize), u16> = point_map(self.points.len());
        for tri in &self.triangles {
            let corners = tri.map(|i| &self.points[usize::from(i)]);
            let middle = corners.iter().map(|p| p.skin).sum::<Vec3>() / 3.0;
            let inset = corners.iter().map(|p| p.inset).sum::<f32>() / 3.0;
            let (part, chart) = chart(middle, inset);
            let (vertices, joints, weights, indices) = &mut meshes[part];
            for (&i, p) in tri.iter().zip(corners) {
                let at = *placed.entry((i, part, chart)).or_insert_with(|| {
                    let normal = normals[usize::from(i)].normalize_or(p.normal);
                    vertices.push(Vertex::new(
                        p.pos.to_array(),
                        normal.to_array(),
                        p.uv.unwrap_or_else(|| uv(part, chart, p)),
                    ));
                    joints.push(p.joints);
                    weights.push(p.weights);
                    (vertices.len() - 1) as u16
                });
                indices.push(at);
            }
        }
        parts
            .into_iter()
            .zip(meshes)
            .map(|((name, material), (vertices, joints, weights, indices))| {
                SkinnedMesh::new(
                    MeshData::new(vertices, indices),
                    joints,
                    weights,
                    skeleton.clone(),
                    material,
                )
                .with_name(name)
                .with_skinning_mode(SkinningMode::DualQuaternion)
            })
            .collect()
    }
}
