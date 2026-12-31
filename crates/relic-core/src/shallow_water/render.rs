//! Displaced [`MeshData`] and RGBA8 height/normal/foam [`Texture2D`] synthesis for
//! [`ShallowWaterField`].

use glam::Vec3;

use super::ShallowWaterField;
use crate::geometry::{MeshData, Vertex};
use crate::texture::Texture2D;

/// Maximum vertex dimension along one axis that fits comfortably inside `u16` triangle indices
/// (`255 * 255 = 65_025 <= u16::MAX`).
const MAX_U16_MESH_AXIS: u32 = 255;

impl ShallowWaterField {
    /// Mesh vertex dimensions `(verts_x, verts_z)` used by [`Self::build_water_mesh`] and
    /// [`Self::update_water_mesh`], clamped so `verts_x * verts_z <= u16::MAX`.
    #[inline]
    pub fn mesh_dimensions(&self) -> (u32, u32) {
        (
            self.config.grid_x.clamp(2, MAX_U16_MESH_AXIS),
            self.config.grid_z.clamp(2, MAX_U16_MESH_AXIS),
        )
    }

    /// Allocates a new displaced `XZ` triangle mesh matching this heightfield's `world_size` and
    /// current wave displacements & analytic surface normals.
    pub fn build_water_mesh(&self) -> MeshData {
        let (vx_count, vz_count) = self.mesh_dimensions();
        let vert_len = (vx_count as usize) * (vz_count as usize);
        let quad_count = ((vx_count - 1) as usize) * ((vz_count - 1) as usize);
        let mut vertices = vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2]); vert_len];
        let mut indices = Vec::with_capacity(quad_count * 6);

        for iz in 0..(vz_count - 1) {
            let row0 = iz * vx_count;
            let row1 = (iz + 1) * vx_count;
            for ix in 0..(vx_count - 1) {
                let i00 = (row0 + ix) as u16;
                let i10 = (row0 + ix + 1) as u16;
                let i01 = (row1 + ix) as u16;
                let i11 = (row1 + ix + 1) as u16;
                // Counter-clockwise upward (+Y) front faces in right-handed +X right, +Y up, +Z toward viewer.
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }

        let mut mesh = MeshData::new(vertices.split_off(0), indices);
        self.write_vertices_into(&mut mesh.vertices, vx_count, vz_count);
        mesh
    }

    /// Updates `mesh` in place with the current displaced surface heights and finite-difference
    /// normals of this [`ShallowWaterField`].
    ///
    /// Reuses existing vertex/index allocations whenever `mesh` already matches
    /// [`Self::mesh_dimensions`], rebuilding topology only on a size mismatch.
    pub fn update_water_mesh(&self, mesh: &mut MeshData) {
        let (vx_count, vz_count) = self.mesh_dimensions();
        let expected_verts = (vx_count as usize) * (vz_count as usize);
        let expected_indices = ((vx_count - 1) as usize) * ((vz_count - 1) as usize) * 6;
        if mesh.vertices.len() != expected_verts || mesh.indices.len() != expected_indices {
            *mesh = self.build_water_mesh();
            return;
        }
        self.write_vertices_into(&mut mesh.vertices, vx_count, vz_count);
        // Refresh cached AABB / BVH if callers previously raycast against `mesh`.
        if mesh.has_cached_bvh() {
            mesh.rebuild_bvh();
        }
    }

    fn write_vertices_into(&self, vertices: &mut [Vertex], vx_count: u32, vz_count: u32) {
        let size = self.config.world_size;
        let half = size * 0.5;
        let inv_vx = 1.0 / ((vx_count - 1) as f32);
        let inv_vz = 1.0 / ((vz_count - 1) as f32);

        if self.at_rest {
            for iz in 0..vz_count {
                let v = (iz as f32) * inv_vz;
                let z = -half.y + v * size.y;
                let row = (iz * vx_count) as usize;
                for ix in 0..vx_count {
                    let u = (ix as f32) * inv_vx;
                    let x = -half.x + u * size.x;
                    vertices[row + ix as usize] = Vertex::new([x, 0.0, z], [0.0, 1.0, 0.0], [u, v]);
                }
            }
            return;
        }

        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let direct_grid = vx_count == self.config.grid_x && vz_count == self.config.grid_z;
        let cell = self.cell_size();

        for iz in 0..vz_count {
            let v = (iz as f32) * inv_vz;
            let z = -half.y + v * size.y;
            let row = (iz * vx_count) as usize;
            for ix in 0..vx_count {
                let u = (ix as f32) * inv_vx;
                let x = -half.x + u * size.x;
                let (y, normal) = if direct_grid {
                    let i = iz as usize;
                    let j = ix as usize;
                    let h = self.height[i * nx + j];
                    let jl = j.saturating_sub(1);
                    let jr = (j + 1).min(nx - 1);
                    let id = i.saturating_sub(1);
                    let iu = (i + 1).min(nz - 1);
                    let dh_dx = (self.height[i * nx + jr] - self.height[i * nx + jl])
                        / (((jr - jl).max(1) as f32) * cell.x);
                    let dh_dz = (self.height[iu * nx + j] - self.height[id * nx + j])
                        / (((iu - id).max(1) as f32) * cell.y);
                    (h, Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or(Vec3::Y))
                } else {
                    self.sample_height_and_normal(x, z)
                };
                vertices[row + ix as usize] = Vertex::new([x, y, z], normal.to_array(), [u, v]);
            }
        }
    }

    /// Packs the current heightfield into a linear RGBA8 [`Texture2D`] of size `grid_x × grid_z`:
    /// * `R`: normal `X` mapped from `-1..=1` to `0..=255`
    /// * `G`: normal `Z` mapped from `-1..=1` to `0..=255`
    /// * `B`: normalized height `0.5 + 0.5 * (height / max_amplitude)` mapped to `0..=255`
    /// * `A`: surface foam density `0.0..=1.0` mapped to `0..=255`
    pub fn encode_surface_texture(&self) -> Texture2D {
        let mut rgba = Vec::new();
        let (w, h) = self.write_surface_texture_rgba(&mut rgba);
        Texture2D::from_linear_rgba8(w, h, rgba)
    }

    /// Writes the linear RGBA8 height/normal/foam data into `rgba` (reusing its capacity) and
    /// returns `(grid_x, grid_z)`.
    pub fn write_surface_texture_rgba(&self, rgba: &mut Vec<u8>) -> (u32, u32) {
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let total_bytes = nx * nz * 4;
        rgba.clear();
        rgba.resize(total_bytes, 0);

        if self.at_rest {
            for px in rgba.as_chunks_mut::<4>().0 {
                *px = [128, 128, 128, 0];
            }
            return (self.config.grid_x, self.config.grid_z);
        }

        let cell = self.cell_size();
        let inv_amp = 0.5 / self.config.max_amplitude.max(1e-4);
        let encode_unit = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;

        for iz in 0..nz {
            let id = iz.saturating_sub(1);
            let iu = (iz + 1).min(nz - 1);
            let span_z = ((iu - id).max(1) as f32) * cell.y;
            let row = iz * nx;
            for ix in 0..nx {
                let jl = ix.saturating_sub(1);
                let jr = (ix + 1).min(nx - 1);
                let span_x = ((jr - jl).max(1) as f32) * cell.x;

                let dh_dx = (self.height[row + jr] - self.height[row + jl]) / span_x;
                let dh_dz = (self.height[iu * nx + ix] - self.height[id * nx + ix]) / span_z;
                let n = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or(Vec3::Y);
                let h_norm = (0.5 + self.height[row + ix] * inv_amp).clamp(0.0, 1.0);
                let f = self.foam[row + ix].clamp(0.0, 1.0);

                let off = (row + ix) * 4;
                rgba[off] = encode_unit(n.x);
                rgba[off + 1] = encode_unit(n.z);
                rgba[off + 2] = (h_norm * 255.0).round() as u8;
                rgba[off + 3] = (f * 255.0).round() as u8;
            }
        }
        (self.config.grid_x, self.config.grid_z)
    }

    /// Encodes an sRGB RGBA8 frothy wake, wave-crest highlight, and wave-trough shading
    /// [`Texture2D`] suitable for an alpha-blended water surface overlay (`BlendMode::Alpha`).
    ///
    /// Calm water (`is_at_rest()`) encodes `alpha = 0` everywhere; active waves highlight aerated
    /// white-aqua crests & hull wakes while subtly deepening wave troughs in marine teal.
    pub fn encode_foam_texture(&self) -> Texture2D {
        let nx = self.config.grid_x as usize;
        let nz = self.config.grid_z as usize;
        let mut rgba = vec![0_u8; nx * nz * 4];
        if !self.at_rest {
            let cell = self.cell_size();
            for iz in 0..nz {
                let id = iz.saturating_sub(1);
                let iu = (iz + 1).min(nz - 1);
                let span_z = ((iu - id).max(1) as f32) * cell.y;
                let row = iz * nx;
                for ix in 0..nx {
                    let jl = ix.saturating_sub(1);
                    let jr = (ix + 1).min(nx - 1);
                    let span_x = ((jr - jl).max(1) as f32) * cell.x;

                    let h = self.height[row + ix];
                    let f = self.foam[row + ix].clamp(0.0, 1.0);
                    let dh_dx = (self.height[row + jr] - self.height[row + jl]) / span_x;
                    let dh_dz = (self.height[iu * nx + ix] - self.height[id * nx + ix]) / span_z;
                    let slope = (dh_dx * dh_dx + dh_dz * dh_dz).sqrt();

                    let crest = ((h - 0.006).max(0.0) * 9.5
                        + slope * 0.55 * (h.max(0.0) * 14.0).min(1.0))
                    .clamp(0.0, 0.88);
                    let trough = ((-h - 0.006).max(0.0) * 8.0).clamp(0.0, 0.46);
                    let white_strength = (f * 0.92 + crest * 0.72).clamp(0.0, 1.0);

                    let off = (row + ix) * 4;
                    if white_strength >= trough * 0.65 && white_strength > 0.018 {
                        let alpha = ((white_strength - 0.018) * 1.05)
                            .powf(0.72)
                            .clamp(0.0, 0.90);
                        // Blend from luminous cyan-aqua on gentle crests to pure white on frothy foam.
                        let foam_mix = (f * 1.25 + crest * 0.45).clamp(0.0, 1.0);
                        rgba[off] = (175.0 + 75.0 * foam_mix).round() as u8;
                        rgba[off + 1] = (242.0 + 12.0 * foam_mix).round() as u8;
                        rgba[off + 2] = 255;
                        rgba[off + 3] = (alpha * 255.0).round() as u8;
                    } else if trough > 0.015 {
                        rgba[off] = 7;
                        rgba[off + 1] = 62;
                        rgba[off + 2] = 84;
                        rgba[off + 3] = (trough * 255.0).round() as u8;
                    }
                }
            }
        }
        Texture2D::from_rgba8(self.config.grid_x, self.config.grid_z, rgba)
    }
}
