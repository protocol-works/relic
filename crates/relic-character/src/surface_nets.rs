//! Dual Surface Nets iso-surface mesh extraction with volume-preserving Taubin `(λ, μ)` smoothing
//! and analytical SDF gradient normals.

use std::f32::consts::TAU;

use glam::Vec3;
use relic_core::{Aabb, MAX_SUBMESH_VERTICES, MeshData, Vertex};

use crate::parallel::for_each_chunk;
use crate::sdf::{DetailRegion, SdfField, SdfGrid, SignRows, positions, within};

/// 12 cube edges as pairs of corner indices `0..8` (`corner = (dz << 2) | (dy << 1) | dx`).
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Corner local `(dx, dy, dz)` offsets for cube corners `0..8`.
const CORNER_OFFSETS: [Vec3; 8] = [
    Vec3::new(0.0, 0.0, 0.0),
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(0.0, 1.0, 0.0),
    Vec3::new(1.0, 1.0, 0.0),
    Vec3::new(0.0, 0.0, 1.0),
    Vec3::new(1.0, 0.0, 1.0),
    Vec3::new(0.0, 1.0, 1.0),
    Vec3::new(1.0, 1.0, 1.0),
];

/// Finest spacing of the unrefined grid.
const MIN_VOXEL: f32 = 0.002;

/// Configuration for Dual Surface Nets extraction and Taubin smoothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceNetsConfig {
    /// Target voxel spacing in meters (automatically coarsened if vertex budget would exceed `max_vertices`).
    pub voxel_size: f32,
    /// Number of two-step volume-preserving Taubin `(λ, μ)` smoothing iterations (default `3`).
    pub smoothing_iterations: u8,
    /// Positive Laplacian forward smoothing factor `λ` (default `0.45`).
    pub taubin_lambda: f32,
    /// Negative Laplacian inflation factor `μ` (`μ < -λ`, default `-0.473`).
    pub taubin_mu: f32,
    /// Damped Newton projection strength pulling smoothed vertices back onto `f(p) = 0` (`0.0..=1.0`, default `0.45`).
    pub iso_projection: f32,
    /// Hard vertex cap (`<= MAX_SUBMESH_VERTICES` = `65,535`, default `60_000`).
    pub max_vertices: usize,
}

impl Default for SurfaceNetsConfig {
    fn default() -> Self {
        Self {
            voxel_size: 0.020,
            smoothing_iterations: 3,
            taubin_lambda: 0.45,
            taubin_mu: -0.473,
            iso_projection: 0.45,
            max_vertices: 60_000,
        }
    }
}

impl SurfaceNetsConfig {
    /// Creates default extraction settings (`2.0 cm` target voxels, 3 Taubin passes, `<= 60,000` vertices).
    pub const fn new() -> Self {
        Self {
            voxel_size: 0.020,
            smoothing_iterations: 3,
            taubin_lambda: 0.45,
            taubin_mu: -0.473,
            iso_projection: 0.45,
            max_vertices: 60_000,
        }
    }

    /// Sets target voxel spacing in meters (`>= 0.002`).
    #[inline]
    #[must_use]
    pub const fn with_voxel_size(mut self, voxel_size: f32) -> Self {
        self.voxel_size = if voxel_size > MIN_VOXEL {
            voxel_size
        } else {
            MIN_VOXEL
        };
        self
    }

    /// Sets the number of volume-preserving Taubin smoothing iterations.
    #[inline]
    #[must_use]
    pub const fn with_smoothing_iterations(mut self, iterations: u8) -> Self {
        self.smoothing_iterations = iterations;
        self
    }

    /// Sets the post-smoothing iso-surface projection factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_iso_projection(mut self, iso_projection: f32) -> Self {
        self.iso_projection = iso_projection;
        self
    }

    /// Sets maximum allowed vertex count (clamped to `MAX_SUBMESH_VERTICES`).
    #[inline]
    #[must_use]
    pub const fn with_max_vertices(mut self, max_vertices: usize) -> Self {
        self.max_vertices = if max_vertices < MAX_SUBMESH_VERTICES {
            max_vertices
        } else {
            MAX_SUBMESH_VERTICES
        };
        self
    }
}

/// Output of [`extract_surface_nets`]: watertight [`MeshData`], the evaluated [`SdfGrid`] (ready
/// for Geodesic Voxel Binding), and per-vertex originating cell indices.
#[derive(Clone, Debug)]
pub struct ExtractedSurface {
    /// Watertight outward-CCW indexed triangle mesh (`vertices.len() <= 65,535`).
    pub mesh: MeshData,
    /// Underlying signed-distance voxel grid used to extract the mesh.
    pub grid: SdfGrid,
    /// Grid cell `(ix, iy, iz)` that spawned each vertex in `mesh.vertices`.
    pub vertex_cells: Vec<[u16; 3]>,
}

/// Extracts a closed, watertight, volume-preserved organic manifold [`MeshData`] from `field`.
///
/// Automatically scales `voxel_size` upward if an initial pass exceeds `config.max_vertices` so
/// the resulting mesh is guaranteed to fit inside `u16` index buffers (`<= 65,535` vertices).
pub fn extract_surface_nets(field: &SdfField, config: &SurfaceNetsConfig) -> ExtractedSurface {
    extract_graded_surface_nets(field, config, &[])
}

/// Like [`extract_surface_nets`], sampling each of `regions` more finely (see
/// [`SdfField::evaluate_graded_grid`]). The result is still one closed manifold.
///
/// If the mesh exceeds `config.max_vertices`, the regions coarsen together with the body.
pub fn extract_graded_surface_nets(
    field: &SdfField,
    config: &SurfaceNetsConfig,
    regions: &[DetailRegion],
) -> ExtractedSurface {
    extract_graded_surface_nets_within(field, config, regions, None)
}

/// Like [`extract_graded_surface_nets`] for the part of the field inside `window` only.
///
/// The surface is closed off where it leaves the window, so a part can be sampled on its own,
/// as finely as it needs, and cut to join the rest.
pub fn extract_graded_surface_nets_within(
    field: &SdfField,
    config: &SurfaceNetsConfig,
    regions: &[DetailRegion],
    window: Option<Aabb>,
) -> ExtractedSurface {
    let cap = config.max_vertices.clamp(256, MAX_SUBMESH_VERTICES);
    let mut h = config.voxel_size.max(MIN_VOXEL);
    if let Some(bounds) = window.or(field.bounds()) {
        let size = bounds.size();
        // Surface area upper bound heuristic so huge creatures start near a safe voxel spacing.
        let approx_area = 2.0 * (size.x * size.y + size.y * size.z + size.z * size.x).max(1e-4);
        let min_h_for_area = (approx_area / (cap as f32 * 0.85)).sqrt();
        if h < min_h_for_area {
            h = min_h_for_area;
        }
    }

    let mut regions = regions.to_vec();
    let (grid, mut positions, vertex_cells, quads) = loop {
        let (grid, signs) = field.sample_grid_within(h, &regions, window);
        match place_dual_vertices_and_quads(&grid, &signs, cap) {
            Ok(res) => break (grid, res.0, res.1, res.2),
            Err(needed) => {
                let ratio = ((needed as f32) / (cap as f32 * 0.94)).sqrt().max(1.03);
                h *= ratio;
                for region in &mut regions {
                    region.voxel_size *= ratio;
                }
            }
        }
    };

    if positions.is_empty() || quads.is_empty() {
        return ExtractedSurface {
            mesh: MeshData::new(Vec::new(), Vec::new()),
            grid,
            vertex_cells: Vec::new(),
        };
    }

    // Volume-preserving Taubin (lambda / mu) smoothing over the quad edge graph.
    if config.smoothing_iterations > 0 {
        taubin_smooth_quads(
            &mut positions,
            &quads,
            config.smoothing_iterations,
            config.taubin_lambda,
            config.taubin_mu,
        );
    }

    // Damped projection back onto `f(p) = 0` + narrow-band AABB-culled analytical SDF normals.
    let proj_alpha = config.iso_projection.clamp(0.0, 1.0);
    let proj_band = grid.voxel_size * 2.0 + 0.05;
    let mut points: Vec<(Vec3, Vec3)> = positions.iter().map(|p| (*p, Vec3::Y)).collect();
    const CHUNK: usize = 512;
    for_each_chunk(&mut points, CHUNK, |at, points| {
        for ((pos, normal), cell) in points.iter_mut().zip(&vertex_cells[at * CHUNK..]) {
            let cell = grid.cell_size(cell[0].into(), cell[1].into(), cell[2].into());
            // Normals follow the finest direction of the cell, snapping the coarsest.
            let grad_eps = cell.min_element() * 0.35;
            let max_snap = cell.max_element() * 0.55;
            if proj_alpha > 1e-4 {
                let (f_raw, g_approx) = field.eval_near_band(*pos, proj_band);
                let f = f_raw.clamp(-max_snap, max_snap);
                *pos -= g_approx * (f * proj_alpha);
            }
            *normal = field.normal_at(*pos, grad_eps);
        }
    });
    let (positions, normals): (Vec<Vec3>, Vec<Vec3>) = points.into_iter().unzip();

    // Compute bounds for clean cylindrical + vertical UVs.
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &positions {
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let inv_h = 1.0 / (max_y - min_y).max(1e-4);

    let mut vertices: Vec<Vertex> = positions
        .iter()
        .zip(normals.iter())
        .map(|(&p, &n)| {
            let u = (0.5 + p.x.atan2(p.z) / TAU).clamp(0.0, 1.0);
            let v = (1.0 - (p.y - min_y) * inv_h).clamp(0.0, 1.0);
            Vertex::new(p.to_array(), n.to_array(), [u, v])
        })
        .collect();

    // Triangulate every quad along its shorter diagonal to maximize triangle quality and preserve
    // exact outward counter-clockwise winding.
    let mut indices = Vec::with_capacity(quads.len() * 6);
    for &[c0, c1, c2, c3] in &quads {
        let p0 = positions[c0 as usize];
        let p1 = positions[c1 as usize];
        let p2 = positions[c2 as usize];
        let p3 = positions[c3 as usize];
        if p0.distance_squared(p2) <= p1.distance_squared(p3) {
            indices.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
        } else {
            indices.extend_from_slice(&[c0, c1, c3, c1, c2, c3]);
        }
    }

    right_stray_normals(&mut vertices, &indices);

    let mut mesh = MeshData::new(vertices, indices);
    mesh.optimize_vertex_cache();

    ExtractedSurface {
        mesh,
        grid,
        vertex_cells,
    }
}

/// Replaces normals that point into the surface by those of the triangles around them.
///
/// In a crevice narrower than a cell, the gradient of the field may belong to the opposite wall.
fn right_stray_normals(vertices: &mut [Vertex], indices: &[u16]) {
    let mut faces = vec![Vec3::ZERO; vertices.len()];
    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| Vec3::from_array(vertices[usize::from(i)].pos));
        let normal = (b - a).cross(c - a);
        for &i in tri {
            faces[usize::from(i)] += normal;
        }
    }
    for (v, face) in vertices.iter_mut().zip(faces) {
        if Vec3::from_array(v.normal).dot(face) < 0.0 {
            v.normal = face.normalize_or(Vec3::Y).to_array();
        }
    }
}

type RawDualMesh = (Vec<Vec3>, Vec<[u16; 3]>, Vec<[u16; 4]>);

fn place_dual_vertices_and_quads(
    grid: &SdfGrid,
    signs: &SignRows,
    max_vertices: usize,
) -> Result<RawDualMesh, usize> {
    let [nx, ny, nz] = grid.dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;
    let cell_index = |cx: usize, cy: usize, cz: usize| -> usize { (cz * cy_n + cy) * cx_n + cx };

    let words = signs.words();

    // The surface passes through the cells whose corners differ in sign.
    let mut mixed = Vec::new();
    let mut total_active = 0_usize;
    for cz in 0..cz_n {
        for cy in 0..cy_n {
            for w in 0..words {
                let (mut any, mut all) = (0, u64::MAX);
                for (iy, iz) in [(cy, cz), (cy + 1, cz), (cy, cz + 1), (cy + 1, cz + 1)] {
                    let (here, next) = (signs.word(w, iy, iz), signs.next(w, iy, iz));
                    any |= here | next;
                    all &= here & next;
                }
                let cells = any & !all & within(w, &(0..cx_n));
                if cells != 0 {
                    total_active += cells.count_ones() as usize;
                    mixed.push((w, cy, cz, cells));
                }
            }
        }
    }
    if total_active > max_vertices {
        return Err(total_active);
    }

    let mut cell_to_vert = vec![u16::MAX; cx_n * cy_n * cz_n];
    let mut vertex_cells: Vec<[u16; 3]> = Vec::with_capacity(total_active);
    for (w, cy, cz, cells) in mixed {
        for cx in positions(w, cells) {
            cell_to_vert[cell_index(cx, cy, cz)] = vertex_cells.len() as u16;
            vertex_cells.push([cx as u16, cy as u16, cz as u16]);
        }
    }
    let mut vertices = vec![Vec3::ZERO; total_active];
    const CHUNK: usize = 2048;
    for_each_chunk(&mut vertices, CHUNK, |at, vertices| {
        for (vertex, cell) in vertices.iter_mut().zip(&vertex_cells[at * CHUNK..]) {
            *vertex = dual_vertex(grid, cell.map(usize::from));
        }
    });

    let mut quads: Vec<[u16; 4]> = Vec::with_capacity(vertices.len());

    // Emit dual quads across interior X, Y, and Z grid edges with exact outward CCW winding.
    // 1. +X edges from (ix, iy, iz) -> (ix + 1, iy, iz), iy in 1..ny-1, iz in 1..nz-1:
    for iz in 1..cz_n {
        for iy in 1..cy_n {
            for w in 0..words {
                let inside = signs.word(w, iy, iz);
                let crossed = (inside ^ signs.next(w, iy, iz)) & within(w, &(0..cx_n));
                for ix in positions(w, crossed) {
                    let c00 = cell_to_vert[cell_index(ix, iy - 1, iz - 1)];
                    let c10 = cell_to_vert[cell_index(ix, iy, iz - 1)];
                    let c11 = cell_to_vert[cell_index(ix, iy, iz)];
                    let c01 = cell_to_vert[cell_index(ix, iy - 1, iz)];
                    if c00 != u16::MAX && c10 != u16::MAX && c11 != u16::MAX && c01 != u16::MAX {
                        if inside & 1 << (ix % 64) != 0 {
                            quads.push([c00, c10, c11, c01]);
                        } else {
                            quads.push([c00, c01, c11, c10]);
                        }
                    }
                }
            }
        }
    }

    // 2. +Y edges from (ix, iy, iz) -> (ix, iy + 1, iz), ix in 1..nx-1, iz in 1..nz-1:
    for iz in 1..cz_n {
        for iy in 0..cy_n {
            for w in 0..words {
                let inside = signs.word(w, iy, iz);
                let crossed = (inside ^ signs.word(w, iy + 1, iz)) & within(w, &(1..cx_n));
                for ix in positions(w, crossed) {
                    let c00 = cell_to_vert[cell_index(ix - 1, iy, iz - 1)];
                    let c10 = cell_to_vert[cell_index(ix, iy, iz - 1)];
                    let c11 = cell_to_vert[cell_index(ix, iy, iz)];
                    let c01 = cell_to_vert[cell_index(ix - 1, iy, iz)];
                    if c00 != u16::MAX && c10 != u16::MAX && c11 != u16::MAX && c01 != u16::MAX {
                        if inside & 1 << (ix % 64) != 0 {
                            quads.push([c00, c01, c11, c10]);
                        } else {
                            quads.push([c00, c10, c11, c01]);
                        }
                    }
                }
            }
        }
    }

    // 3. +Z edges from (ix, iy, iz) -> (ix, iy, iz + 1), ix in 1..nx-1, iy in 1..ny-1:
    for iz in 0..cz_n {
        for iy in 1..cy_n {
            for w in 0..words {
                let inside = signs.word(w, iy, iz);
                let crossed = (inside ^ signs.word(w, iy, iz + 1)) & within(w, &(1..cx_n));
                for ix in positions(w, crossed) {
                    let c00 = cell_to_vert[cell_index(ix - 1, iy - 1, iz)];
                    let c10 = cell_to_vert[cell_index(ix, iy - 1, iz)];
                    let c11 = cell_to_vert[cell_index(ix, iy, iz)];
                    let c01 = cell_to_vert[cell_index(ix - 1, iy, iz)];
                    if c00 != u16::MAX && c10 != u16::MAX && c11 != u16::MAX && c01 != u16::MAX {
                        if inside & 1 << (ix % 64) != 0 {
                            quads.push([c00, c10, c11, c01]);
                        } else {
                            quads.push([c00, c01, c11, c10]);
                        }
                    }
                }
            }
        }
    }

    Ok((vertices, vertex_cells, quads))
}

/// Middle of the points where the surface crosses the edges of `cell`.
fn dual_vertex(grid: &SdfGrid, [cx, cy, cz]: [usize; 3]) -> Vec3 {
    let corners: [f32; 8] = std::array::from_fn(|i| {
        grid.values[grid.linear_index(cx + (i & 1), cy + (i >> 1 & 1), cz + (i >> 2))]
    });
    let mut sum = Vec3::ZERO;
    let mut crossings = 0_u32;
    for &(a, b) in &CUBE_EDGES {
        let (da, db) = (corners[a], corners[b]);
        if (da <= 0.0) != (db <= 0.0) {
            let denom = da - db;
            let t = if denom.abs() > 1e-8 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            sum += CORNER_OFFSETS[a].lerp(CORNER_OFFSETS[b], t);
            crossings += 1;
        }
    }
    let local = if crossings > 0 {
        sum / (crossings as f32)
    } else {
        Vec3::splat(0.5)
    };
    grid.voxel_pos(cx, cy, cz) + local * grid.cell_size(cx, cy, cz)
}

/// Fast allocation-lean umbrella Laplacian / Taubin `(λ, μ)` smoother accumulating directly over
/// quad edges (`2×` per shared interior quad edge = uniform edge weight!).
fn taubin_smooth_quads(
    positions: &mut [Vec3],
    quads: &[[u16; 4]],
    iterations: u8,
    lambda: f32,
    mu: f32,
) {
    let n = positions.len();
    let mut sum_neighbors = vec![Vec3::ZERO; n];
    let mut degree = vec![0_u32; n];

    let apply_pass = |pos: &mut [Vec3], sum_buf: &mut [Vec3], deg_buf: &mut [u32], factor: f32| {
        sum_buf.fill(Vec3::ZERO);
        deg_buf.fill(0);
        for &[a, b, c, d] in quads {
            for (u, v) in [(a, b), (b, c), (c, d), (d, a)] {
                let ui = u as usize;
                let vi = v as usize;
                sum_buf[ui] += pos[vi];
                deg_buf[ui] += 1;
            }
        }
        for i in 0..pos.len() {
            let deg = deg_buf[i];
            if deg > 0 {
                let avg = sum_buf[i] / (deg as f32);
                pos[i] += (avg - pos[i]) * factor;
            }
        }
    };

    for _ in 0..iterations {
        apply_pass(positions, &mut sum_neighbors, &mut degree, lambda);
        apply_pass(positions, &mut sum_neighbors, &mut degree, mu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_normal_that_points_inwards_is_replaced_by_that_of_its_faces() {
        let vertex = |x: f32, z: f32, normal: [f32; 3]| Vertex::new([x, 0.0, z], normal, [0.0; 2]);
        let slanted = Vec3::new(0.6, 0.8, 0.0).to_array();
        let mut vertices = [
            vertex(0.0, 0.0, [0.0, -1.0, 0.0]),
            vertex(0.0, 1.0, slanted),
            vertex(1.0, 0.0, slanted),
        ];
        right_stray_normals(&mut vertices, &[0, 1, 2]);
        assert_eq!(vertices[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(vertices[1].normal, slanted, "a sound normal stays");
    }
}
