//! CPU mesh builders used by the passes (exposed for custom pipelines and tests).

use std::f32::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};

/// A unit-cube vertex: position in `-0.5..=0.5`, outward normal, and face UV.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CubeVertex {
    /// Position.
    pub pos: [f32; 3],
    /// Outward face normal.
    pub normal: [f32; 3],
    /// Per-face UV in `0..=1`.
    pub uv: [f32; 2],
}

/// A unit-sphere vertex (position doubles as the normal).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SphereVertex {
    /// Position on the unit sphere.
    pub pos: [f32; 3],
    /// Outward normal.
    pub normal: [f32; 3],
}

/// 24 vertices / 36 indices of a flat-shaded unit cube with counter-clockwise front faces.
pub fn unit_cube() -> (Vec<CubeVertex>, Vec<u16>) {
    // (normal, tangent u, tangent v) per face; corners are n/2 ± u/2 ± v/2.
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    let corners = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (fi, (n, u, v)) in faces.iter().enumerate() {
        let base = (fi * 4) as u16;
        for [cu, cv] in corners {
            let pos = [
                n[0] * 0.5 + u[0] * cu + v[0] * cv,
                n[1] * 0.5 + u[1] * cu + v[1] * cv,
                n[2] * 0.5 + u[2] * cu + v[2] * cv,
            ];
            verts.push(CubeVertex {
                pos,
                normal: *n,
                uv: [cu + 0.5, cv + 0.5],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

/// A UV sphere with `stacks × slices` quads and outward counter-clockwise winding.
pub fn uv_sphere(stacks: u32, slices: u32) -> (Vec<SphereVertex>, Vec<u16>) {
    let stacks = stacks.max(2);
    let slices = slices.max(3);
    let mut verts = Vec::with_capacity(((stacks + 1) * (slices + 1)) as usize);
    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);
    for i in 0..=stacks {
        let phi = i as f32 / stacks as f32 * PI;
        let (sin_phi, cos_phi) = phi.sin_cos();
        for j in 0..=slices {
            let theta = j as f32 / slices as f32 * TAU;
            let p = [sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin()];
            verts.push(SphereVertex { pos: p, normal: p });
        }
    }
    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = (i * stride + j) as u16;
            let b = ((i + 1) * stride + j) as u16;
            let c = ((i + 1) * stride + j + 1) as u16;
            let d = (i * stride + j + 1) as u16;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
    (verts, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn tri_normal(p: [[f32; 3]; 3]) -> Vec3 {
        let [a, b, c] = p.map(Vec3::from);
        (b - a).cross(c - a)
    }

    #[test]
    fn cube_faces_wind_counter_clockwise_outward() {
        let (v, i) = unit_cube();
        assert_eq!((v.len(), i.len()), (24, 36));
        for tri in i.as_chunks::<3>().0 {
            let p = [
                v[tri[0] as usize].pos,
                v[tri[1] as usize].pos,
                v[tri[2] as usize].pos,
            ];
            let n = Vec3::from(v[tri[0] as usize].normal);
            assert!(tri_normal(p).dot(n) > 0.0, "face {n} winds inward");
        }
    }

    #[test]
    fn sphere_faces_wind_outward() {
        let (v, i) = uv_sphere(8, 12);
        for tri in i.as_chunks::<3>().0 {
            let p = [
                v[tri[0] as usize].pos,
                v[tri[1] as usize].pos,
                v[tri[2] as usize].pos,
            ];
            let centroid = (Vec3::from(p[0]) + Vec3::from(p[1]) + Vec3::from(p[2])) / 3.0;
            let n = tri_normal(p);
            // Degenerate pole triangles have zero area; skip them.
            if n.length_squared() > 1e-10 {
                assert!(n.dot(centroid) > 0.0);
            }
        }
    }
}
