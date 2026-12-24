//! Joins the finely sampled head to the coarser body at a level cut through the neck.

use std::collections::HashMap;

use glam::Vec3;
use relic_core::{MeshData, Vertex};

use crate::sdf::SdfField;

/// Cuts `body` below and `head` above the height `y` and closes the gap between the two rims.
///
/// Both must be extracted from `field`, whose section at `y` must be a single outline around
/// `center`. `None` if one of them does not reach the cut, or both together are too large.
pub(super) fn join_at(
    y: f32,
    center: Vec3,
    field: &SdfField,
    body: &MeshData,
    head: &MeshData,
) -> Option<MeshData> {
    let mut lower = Half::cut(body, |v| y - v.y)?;
    let mut upper = Half::cut(head, |v| v.y - y)?;
    lower.settle_rim(y, center, field);
    upper.settle_rim(y, center, field);

    let base = u16::try_from(lower.vertices.len()).ok()?;
    u16::try_from(lower.vertices.len() + upper.vertices.len()).ok()?;
    let mut vertices = lower.vertices;
    vertices.extend(upper.vertices);
    let mut indices = lower.indices;
    indices.extend(upper.indices.iter().map(|i| i + base));

    // Walk both rims around the neck, always advancing the one that lags behind.
    let (a, b) = (&lower.rim, &upper.rim);
    let turn = |rim: &[(f32, u16)], i: usize| {
        rim[i % rim.len()].0 + std::f32::consts::TAU * (i / rim.len()) as f32
    };
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let (at, bt) = (a[i % a.len()].1, b[j % b.len()].1 + base);
        let lower_next = j == b.len() || (i < a.len() && turn(a, i + 1) <= turn(b, j + 1));
        if lower_next {
            i += 1;
            indices.extend([at, a[i % a.len()].1, bt]);
        } else {
            j += 1;
            indices.extend([at, b[j % b.len()].1 + base, bt]);
        }
    }
    Some(MeshData::new(vertices, indices))
}

/// The part of a mesh on one side of the cut.
struct Half {
    vertices: Vec<Vertex>,
    indices: Vec<u16>,
    /// Vertices on the cut with their angle around the neck, ascending.
    rim: Vec<(f32, u16)>,
}

impl Half {
    /// Keeps the part of `mesh` where `inside` is positive, splitting triangles along the edge.
    fn cut(mesh: &MeshData, inside: impl Fn(Vec3) -> f32) -> Option<Self> {
        let depth: Vec<f32> = mesh
            .vertices
            .iter()
            .map(|v| inside(Vec3::from_array(v.pos)))
            .collect();
        let mut out = Self {
            vertices: Vec::with_capacity(mesh.vertices.len()),
            indices: Vec::with_capacity(mesh.indices.len()),
            rim: Vec::new(),
        };
        let mut kept = vec![u16::MAX; mesh.vertices.len()];
        let mut splits: HashMap<(u16, u16), u16> = HashMap::new();
        for tri in mesh.indices.as_chunks::<3>().0 {
            let mut polygon: [u16; 4] = [0; 4];
            let mut n = 0;
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let (da, db) = (depth[usize::from(a)], depth[usize::from(b)]);
                if da > 0.0 {
                    let slot = &mut kept[usize::from(a)];
                    if *slot == u16::MAX {
                        *slot = u16::try_from(out.vertices.len()).ok()?;
                        out.vertices.push(mesh.vertices[usize::from(a)]);
                    }
                    polygon[n] = *slot;
                    n += 1;
                }
                if (da > 0.0) != (db > 0.0) {
                    let at = match splits.get(&(a.min(b), a.max(b))) {
                        Some(&at) => at,
                        None => {
                            let at = u16::try_from(out.vertices.len()).ok()?;
                            let (va, vb) = (
                                &mesh.vertices[usize::from(a)],
                                &mesh.vertices[usize::from(b)],
                            );
                            let t = da / (da - db);
                            let pos = Vec3::from_array(va.pos).lerp(Vec3::from_array(vb.pos), t);
                            out.vertices
                                .push(Vertex::new(pos.to_array(), va.normal, va.uv));
                            out.rim.push((0.0, at));
                            splits.insert((a.min(b), a.max(b)), at);
                            at
                        }
                    };
                    polygon[n] = at;
                    n += 1;
                }
            }
            for k in 2..n {
                out.indices.extend([polygon[0], polygon[k - 1], polygon[k]]);
            }
        }
        (out.rim.len() >= 3 && !out.indices.is_empty()).then_some(out)
    }

    /// Puts the rim exactly onto the surface, with the same normals on both sides of the cut,
    /// and sorts it around the neck.
    fn settle_rim(&mut self, y: f32, center: Vec3, field: &SdfField) {
        for (angle, at) in &mut self.rim {
            let v = &mut self.vertices[usize::from(*at)];
            let mut p = Vec3::from_array(v.pos);
            for _ in 0..3 {
                let (d, g) = field.eval_near_band(p, 0.05);
                let level = Vec3::new(g.x, 0.0, g.z);
                p -= level * (d / level.length_squared().max(0.2));
            }
            p.y = y;
            v.pos = p.to_array();
            v.normal = field.normal_at(p, 0.002).to_array();
            *angle = (p.x - center.x).atan2(p.z - center.z);
        }
        self.rim.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf::SdfPrimitive;
    use crate::surface_nets::{SurfaceNetsConfig, extract_surface_nets};

    #[test]
    fn two_samplings_of_a_column_join_without_a_gap() {
        let mut field = SdfField::new();
        field.add_union(SdfPrimitive::capsule(Vec3::ZERO, Vec3::Y * 0.4, 0.06), 0.0);
        let sample = |voxel: f32| {
            extract_surface_nets(&field, &SurfaceNetsConfig::new().with_voxel_size(voxel)).mesh
        };
        let Some(mesh) = join_at(0.2, Vec3::ZERO, &field, &sample(0.024), &sample(0.009)) else {
            panic!("the column reaches the cut");
        };
        let mut edges: HashMap<(u16, u16), i32> = HashMap::new();
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            for (a, b) in [(a, b), (b, c), (c, a)] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
            }
        }
        // Every edge is walked once in each direction, so the surface is closed and its
        // triangles agree on which side is out.
        assert!(edges.values().all(|n| *n == 0));
    }
}
