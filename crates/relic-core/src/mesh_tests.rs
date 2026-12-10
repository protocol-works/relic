//! Shared assertions for procedural mesh builders: well-formed attributes, outward winding,
//! watertightness, and enclosed volume.

use std::collections::HashMap;

use glam::Vec3;

use crate::geometry::MeshData;

fn corners(mesh: &MeshData, tri: &[u16; 3]) -> [Vec3; 3] {
    tri.map(|i| Vec3::from(mesh.vertices[usize::from(i)].pos))
}

/// Unit normals, `0..=1` UVs, in-range indices, and no zero-area triangles.
pub(crate) fn assert_well_formed(mesh: &MeshData) {
    assert!(!mesh.is_empty(), "mesh has no triangles");
    assert_eq!(mesh.indices.len() % 3, 0);
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    for v in &mesh.vertices {
        assert!(
            Vec3::from(v.pos).is_finite(),
            "non-finite position {:?}",
            v.pos
        );
        let len = Vec3::from(v.normal).length();
        assert!(
            (len - 1.0).abs() < 1e-3,
            "unnormalized normal {:?}",
            v.normal
        );
        assert!(
            (0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]),
            "uv out of range: {:?}",
            v.uv
        );
    }
    for tri in mesh.indices.as_chunks::<3>().0 {
        assert!(tri.iter().all(|&i| usize::from(i) < mesh.vertices.len()));
        let [a, b, c] = corners(mesh, tri);
        assert!(
            (b - a).cross(c - a).length_squared() > 1e-16,
            "degenerate triangle {a} {b} {c}"
        );
    }
}

/// Every triangle winds counter-clockwise around its averaged vertex normals.
pub(crate) fn assert_faces_match_normals(mesh: &MeshData) {
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = corners(mesh, tri);
        let face = (b - a).cross(c - a).normalize();
        let shading: Vec3 = tri
            .iter()
            .map(|&i| Vec3::from(mesh.vertices[usize::from(i)].normal))
            .sum();
        assert!(
            face.dot(shading.normalize()) > 0.2,
            "triangle {a} {b} {c} winds against its vertex normals ({face} vs {shading})"
        );
    }
}

/// Counts of each directed edge after welding vertices that share a position.
fn welded_edges(mesh: &MeshData) -> HashMap<([i64; 3], [i64; 3]), i32> {
    let aabb = mesh.local_aabb().expect("mesh bounds");
    let inv = 2e4 / aabb.size().max_element().max(1e-4);
    let key = |p: Vec3| -> [i64; 3] {
        [
            (p.x * inv).round() as i64,
            (p.y * inv).round() as i64,
            (p.z * inv).round() as i64,
        ]
    };
    let mut edges = HashMap::new();
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = corners(mesh, tri).map(key);
        for (from, to) in [(a, b), (b, c), (c, a)] {
            assert_ne!(from, to, "triangle collapses after welding");
            *edges.entry((from, to)).or_insert(0) += 1;
        }
    }
    edges
}

/// The surface is a closed, consistently oriented 2-manifold: after welding coincident
/// positions, every directed edge is used exactly once and so is its opposite.
pub(crate) fn assert_watertight(mesh: &MeshData) {
    let edges = welded_edges(mesh);
    for (&(from, to), &count) in &edges {
        assert_eq!(count, 1, "edge {from:?} -> {to:?} used {count} times");
        assert_eq!(
            edges.get(&(to, from)).copied().unwrap_or(0),
            1,
            "edge {from:?} -> {to:?} has no opposite twin (open boundary)"
        );
    }
}

/// Number of welded edges bordering only one triangle (`0` for a closed surface).
pub(crate) fn boundary_edge_count(mesh: &MeshData) -> usize {
    let edges = welded_edges(mesh);
    edges
        .keys()
        .filter(|&&(from, to)| !edges.contains_key(&(to, from)))
        .count()
}

/// Enclosed volume by the divergence theorem (positive when faces wind outward).
pub(crate) fn signed_volume(mesh: &MeshData) -> f32 {
    let sum: f64 = mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = corners(mesh, tri).map(|p| p.as_dvec3());
            a.dot(b.cross(c)) / 6.0
        })
        .sum();
    sum as f32
}

/// Total triangle area.
pub(crate) fn surface_area(mesh: &MeshData) -> f32 {
    mesh.indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = corners(mesh, tri);
            (b - a).cross(c - a).length() * 0.5
        })
        .sum()
}

/// Asserts `actual` is within `tolerance` (relative to `expected`) of `expected`.
pub(crate) fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "expected {expected}, got {actual} (tolerance {tolerance})"
    );
}
