//! Deterministic `8 × 8 × 8` Lipschitz brick-pruned 3D SDF baker, scene primitive extractor, and
//! compact `R16Float` / `Rgba8Unorm` packers for [`super::GlobalSdfVolume`].

use glam::{Mat4, Vec3};

use super::{GlobalSdfConfig, GlobalSdfVolume, SdfPrimitive, SdfPrimitiveShape};
use crate::bvh::point_aabb_distance_sq;
use crate::parallel::{available_threads, parallel_map_on};
use crate::raycast::Aabb;
use crate::world::Scene;

const BRICK_EDGE: u32 = 8;

/// Precomputed inverse basis and conservative bounds accelerating per-voxel evaluation of an
/// [`SdfPrimitive`].
pub(super) struct PreparedPrimitive<'a> {
    shape: &'a SdfPrimitiveShape,
    origin: Vec3,
    /// Unit local X, Y, Z axes expressed in world space.
    axis_x: Vec3,
    axis_y: Vec3,
    axis_z: Vec3,
    /// Positive scale factors along local X, Y, Z.
    scale: Vec3,
    min_scale: f32,
    uniform_xz: bool,
    uniform_xyz: bool,
    world_aabb: Aabb,
}

impl<'a> PreparedPrimitive<'a> {
    pub(super) fn from_primitive(prim: &'a SdfPrimitive) -> Self {
        let m = prim.world_from_local;
        let col_x = m.x_axis.truncate();
        let col_y = m.y_axis.truncate();
        let col_z = m.z_axis.truncate();
        let origin = m.w_axis.truncate();

        let sx = col_x.length().max(1.0e-6);
        let sy = col_y.length().max(1.0e-6);
        let sz = col_z.length().max(1.0e-6);
        let scale = Vec3::new(sx, sy, sz);
        let min_scale = sx.min(sy.min(sz));
        let uniform_xz = (sx - sz).abs() <= 1.0e-4 * sx.max(sz);
        let uniform_xyz = uniform_xz && (sx - sy).abs() <= 1.0e-4 * sx.max(sy);

        Self {
            shape: &prim.shape,
            origin,
            axis_x: col_x / sx,
            axis_y: col_y / sy,
            axis_z: col_z / sz,
            scale,
            min_scale,
            uniform_xz,
            uniform_xyz,
            world_aabb: prim.world_aabb(),
        }
    }

    /// Evaluates a 1-Lipschitz world-space signed distance (`|d(a) - d(b)| <= ||a - b||`), exact
    /// under rigid + uniform scale (and exact under arbitrary non-uniform scale for `Box` and
    /// XZ-uniform `Cylinder`/`Capsule`).
    #[inline]
    pub(super) fn signed_distance(&self, world_pos: Vec3) -> f32 {
        let rel = world_pos - self.origin;
        // Project into the orthonormal local frame (still in world-metre units).
        let unscaled = Vec3::new(
            rel.dot(self.axis_x),
            rel.dot(self.axis_y),
            rel.dot(self.axis_z),
        );

        match self.shape {
            SdfPrimitiveShape::Box { half_extents } => {
                let h = half_extents.abs() * self.scale;
                let q = unscaled.abs() - h;
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            SdfPrimitiveShape::Sphere { radius } if self.uniform_xyz => {
                unscaled.length() - radius.abs() * self.scale.x
            }
            SdfPrimitiveShape::Capsule {
                radius,
                half_height,
            } if self.uniform_xz => {
                let hh = half_height.abs() * self.scale.y;
                let q = Vec3::new(
                    unscaled.x,
                    unscaled.y - unscaled.y.clamp(-hh, hh),
                    unscaled.z,
                );
                q.length() - radius.abs() * self.scale.x
            }
            SdfPrimitiveShape::Cylinder {
                radius,
                half_height,
            } if self.uniform_xz => {
                let r_xz = glam::Vec2::new(unscaled.x, unscaled.z).length();
                let d = glam::Vec2::new(
                    r_xz - radius.abs() * self.scale.x,
                    unscaled.y.abs() - half_height.abs() * self.scale.y,
                );
                d.max(glam::Vec2::ZERO).length() + d.x.max(d.y).min(0.0)
            }
            SdfPrimitiveShape::Torus {
                major_radius,
                minor_radius,
            } if self.uniform_xyz => {
                let q = glam::Vec2::new(
                    glam::Vec2::new(unscaled.x, unscaled.y).length()
                        - major_radius.abs() * self.scale.x,
                    unscaled.z,
                );
                q.length() - minor_radius.abs() * self.scale.x
            }
            other => {
                let local_p = unscaled / self.scale;
                other.local_signed_distance(local_p) * self.min_scale
            }
        }
    }
}

/// Bakes the contiguous `z * ny * nx + y * nx + x` `f32` voxel array using `8 × 8 × 8`
/// 1-Lipschitz brick pruning across [`parallel_map_on`].
pub(super) fn bake_voxels(cfg: &GlobalSdfConfig, primitives: &[SdfPrimitive]) -> Vec<f32> {
    let [nx, ny, nz] = cfg.resolution;
    let total = (nx as usize) * (ny as usize) * (nz as usize);
    let diag = (cfg.bounds_max - cfg.bounds_min).length().max(1.0);
    if primitives.is_empty() {
        return vec![diag; total];
    }

    let prepared: Vec<PreparedPrimitive<'_>> = primitives
        .iter()
        .map(PreparedPrimitive::from_primitive)
        .collect();
    let voxel_size = cfg.voxel_size();

    let bx_count = nx.div_ceil(BRICK_EDGE);
    let by_count = ny.div_ceil(BRICK_EDGE);
    let bz_count = nz.div_ceil(BRICK_EDGE);
    let brick_total = (bx_count * by_count * bz_count) as usize;

    struct BrickOut {
        x0: u32,
        y0: u32,
        z0: u32,
        wx: u32,
        wy: u32,
        wz: u32,
        values: Vec<f32>,
    }

    let bricks = parallel_map_on(available_threads(), brick_total, 8, |brick_idx| {
        let bxy = (bx_count * by_count) as usize;
        let bz = (brick_idx / bxy) as u32;
        let rem = brick_idx % bxy;
        let by = (rem / bx_count as usize) as u32;
        let bx = (rem % bx_count as usize) as u32;

        let x0 = bx * BRICK_EDGE;
        let y0 = by * BRICK_EDGE;
        let z0 = bz * BRICK_EDGE;
        let wx = (nx - x0).min(BRICK_EDGE);
        let wy = (ny - y0).min(BRICK_EDGE);
        let wz = (nz - z0).min(BRICK_EDGE);

        let first_center = cfg.bounds_min
            + Vec3::new(x0 as f32 + 0.5, y0 as f32 + 0.5, z0 as f32 + 0.5) * voxel_size;
        let last_center = cfg.bounds_min
            + Vec3::new(
                (x0 + wx - 1) as f32 + 0.5,
                (y0 + wy - 1) as f32 + 0.5,
                (z0 + wz - 1) as f32 + 0.5,
            ) * voxel_size;
        let brick_center = (first_center + last_center) * 0.5;
        let brick_radius = (last_center - first_center).length() * 0.5;

        // Pass 1: find tight upper bound on minimum distance at `brick_center`, skipping costly
        // BVH queries when a primitive's AABB lower bound already exceeds the running best.
        let mut center_dists = Vec::with_capacity(prepared.len());
        let mut best_center = diag;
        for p in &prepared {
            let aabb_lb = point_aabb_distance_sq(brick_center, &p.world_aabb).sqrt();
            if aabb_lb > best_center + 2.0 * brick_radius + 1.0e-3 {
                center_dists.push(f32::INFINITY);
                continue;
            }
            let d = p.signed_distance(brick_center);
            if d < best_center {
                best_center = d;
            }
            center_dists.push(d);
        }

        // Pass 2: retain only primitives whose 1-Lipschitz lower bound over the brick can beat
        // `best_center + brick_radius`.
        let prune_limit = best_center + 2.0 * brick_radius + 1.0e-3;
        let active: Vec<usize> = center_dists
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d <= prune_limit).then_some(i))
            .collect();

        let mut values = Vec::with_capacity((wx * wy * wz) as usize);
        for dz in 0..wz {
            let pz = cfg.bounds_min.z + ((z0 + dz) as f32 + 0.5) * voxel_size.z;
            for dy in 0..wy {
                let py = cfg.bounds_min.y + ((y0 + dy) as f32 + 0.5) * voxel_size.y;
                for dx in 0..wx {
                    let px = cfg.bounds_min.x + ((x0 + dx) as f32 + 0.5) * voxel_size.x;
                    let pos = Vec3::new(px, py, pz);
                    let mut best = diag;
                    for &pi in &active {
                        let d = prepared[pi].signed_distance(pos);
                        if d < best {
                            best = d;
                        }
                    }
                    values.push(best);
                }
            }
        }

        BrickOut {
            x0,
            y0,
            z0,
            wx,
            wy,
            wz,
            values,
        }
    });

    let mut voxels = vec![diag; total];
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    for b in bricks {
        let mut src = 0_usize;
        for dz in 0..b.wz {
            let z = (b.z0 + dz) as usize;
            for dy in 0..b.wy {
                let y = (b.y0 + dy) as usize;
                let dst_start = (z * ny_u + y) * nx_u + b.x0 as usize;
                let w = b.wx as usize;
                voxels[dst_start..dst_start + w].copy_from_slice(&b.values[src..src + w]);
                src += w;
            }
        }
    }
    voxels
}

/// Extracts visible shadow-casting scene meshes (`Mesh`, `InstancedMesh`, and `BatchedMesh`) into
/// world-space [`SdfPrimitive`]s for [`GlobalSdfVolume::bake_scene`].
#[must_use]
pub fn extract_scene_sdf_primitives(scene: &Scene) -> Vec<SdfPrimitive> {
    let graph = scene.graph();
    let worlds = graph.world_matrices_slice();
    let vis = graph.world_visibility_slice();
    let mut out = Vec::new();

    for entry in scene.meshes() {
        if !entry.cast_shadow || entry.material.wireframe {
            continue;
        }
        let idx = entry.node.index();
        if !vis.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let world = worlds.get(idx).copied().unwrap_or(Mat4::IDENTITY);
        let shape = match entry.morphed_mesh_data() {
            Some(morphed) => SdfPrimitiveShape::from_mesh(std::sync::Arc::new(morphed)),
            None => SdfPrimitiveShape::from_geometry(&entry.geometry),
        };
        out.push(SdfPrimitive::new(shape, world));
    }

    for entry in &scene.instanced_meshes {
        if !entry.mesh.cast_shadow || entry.mesh.material.wireframe {
            continue;
        }
        let idx = entry.node.index();
        if !vis.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let node_world = worlds.get(idx).copied().unwrap_or(Mat4::IDENTITY);
        let shape = SdfPrimitiveShape::from_geometry(entry.mesh.geometry());
        for &inst_mat in entry.mesh.matrices() {
            out.push(SdfPrimitive::new(shape.clone(), node_world * inst_mat));
        }
    }

    for entry in &scene.batched_meshes {
        if !entry.mesh.cast_shadow || entry.mesh.material.wireframe {
            continue;
        }
        let idx = entry.node.index();
        if !vis.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let node_world = worlds.get(idx).copied().unwrap_or(Mat4::IDENTITY);
        for gid in 0..(entry.mesh.geometry_count() as u32) {
            let Some(part) = entry.mesh.part(gid) else {
                continue;
            };
            let shape = SdfPrimitiveShape::from_geometry(part.geometry());
            for &inst_mat in part.matrices() {
                out.push(SdfPrimitive::new(shape.clone(), node_world * inst_mat));
            }
        }
    }

    out
}

/// Packs a [`GlobalSdfVolume`] as signed-bias distance + outward unit gradient `Rgba8Unorm` bytes.
pub(super) fn pack_volume_rgba8(volume: &GlobalSdfVolume) -> Vec<u8> {
    let [nx, ny, nz] = volume.resolution();
    let band = ((volume.bounds_max() - volume.bounds_min()).length() * 0.5).max(0.25);
    let inv_band = 1.0 / band;
    let total = (nx as usize) * (ny as usize) * (nz as usize);
    let mut out = Vec::with_capacity(total * 4);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let d = volume.voxel([x, y, z]);
                let pos = volume.voxel_center([x, y, z]);
                let n = volume.sample_gradient(pos);
                let r = ((0.5 + 0.5 * (d * inv_band).clamp(-1.0, 1.0)) * 255.0).round() as u8;
                let g = ((0.5 + 0.5 * n.x.clamp(-1.0, 1.0)) * 255.0).round() as u8;
                let b = ((0.5 + 0.5 * n.y.clamp(-1.0, 1.0)) * 255.0).round() as u8;
                let a = ((0.5 + 0.5 * n.z.clamp(-1.0, 1.0)) * 255.0).round() as u8;
                out.extend_from_slice(&[r, g, b, a]);
            }
        }
    }
    out
}

/// Encodes an `f32` signed distance into IEEE-754 binary16 (`u16` bit pattern, clamped to finite
/// `±65504.0` half-float range) using deterministic round-to-nearest-even.
#[inline]
#[must_use]
pub fn encode_sdf_f16(value: f32) -> u16 {
    let v = if value.is_finite() {
        value.clamp(-65_504.0, 65_504.0)
    } else if value.is_sign_negative() {
        -65_504.0
    } else {
        65_504.0
    };
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp > 112 {
        let h_exp = (exp - 112) as u32;
        let round_bit = 0x1000_u32;
        let sticky = mant & 0x0fff;
        let q = mant >> 13;
        let lsb = q & 1;
        let rounded = q + u32::from((mant & round_bit) != 0 && (sticky != 0 || lsb != 0));
        let combined = (h_exp << 10) + rounded;
        if combined >= 0x7c00 {
            return sign | 0x7bff;
        }
        return sign | (combined as u16);
    }

    if exp >= 102 {
        let m = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let round_bit = 1_u32 << (shift - 1);
        let sticky = m & (round_bit - 1);
        let q = m >> shift;
        let lsb = q & 1;
        let rounded = q + u32::from((m & round_bit) != 0 && (sticky != 0 || lsb != 0));
        return sign | (rounded as u16);
    }

    sign
}

/// Decodes an IEEE-754 binary16 (`u16`) signed distance back to `f32`.
#[inline]
#[must_use]
pub fn decode_sdf_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127_i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }

    if exp == 31 {
        let f_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }

    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}
