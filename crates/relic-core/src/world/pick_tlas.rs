//! Lazily cached top-level AABB BVH ([`MeshPickTlas`]) over [`super::Scene::meshes`] for
//! `O(log N)` scene picking ([`super::Scene::pick_within`]) on large mesh-node scenes.

use glam::{Mat4, Vec3};

use super::query::pierces_local_aabb_within;
use super::{MeshEntry, Scene, raycast_geometry_entry_within, raycast_morphed_mesh_entry};
use crate::camera::Ray;
use crate::geometry::{Geometry, MeshData};
use crate::raycast::{Aabb, RayHit};
use crate::scene::NodeId;
use crate::transform_aabb;

/// Minimum [`Scene::meshes`] count before building a [`MeshPickTlas`]. Small scenes stay linear
/// with zero allocation overhead.
pub(super) const TLAS_MIN_MESHES: usize = 32;

/// Meshes per leaf chunk in [`MeshPickTlas`].
const CHUNK: usize = 16;

/// Maximum bottom-up binary hierarchy depth (supports up to `CHUNK * 2^28` meshes).
const MAX_LEVELS: usize = 30;

const ZERO_AABB: Aabb = Aabb {
    min: Vec3::ZERO,
    max: Vec3::ZERO,
};

#[inline]
fn union_aabb(a: Aabb, b: Aabb) -> Aabb {
    Aabb {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
    }
}

/// Spreads the low 10 bits of `v` into every third bit of a 30-bit Morton code.
#[inline]
fn spread_bits(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn safe_reciprocal(dir: Vec3) -> Vec3 {
    let inv = |c: f32| {
        if c == 0.0 { f32::INFINITY } else { 1.0 / c }
    };
    Vec3::new(inv(dir.x), inv(dir.y), inv(dir.z))
}

/// Entry distance of `origin + t * dir` into `aabb`, or `None` when the ray misses or enters at
/// or beyond `max_t`.
#[inline]
fn ray_enters(origin: Vec3, inv_dir: Vec3, aabb: &Aabb, max_t: f32) -> Option<f32> {
    let t0 = (aabb.min - origin) * inv_dir;
    let t1 = (aabb.max - origin) * inv_dir;
    let enter = t0.min(t1).max_element().max(0.0);
    let exit = t0.max(t1).min_element();
    (exit >= enter && enter < max_t).then_some(enter)
}

/// Morton-sorted bottom-up binary AABB BVH over a scene's [`MeshEntry`] list.
#[derive(Clone, Debug)]
pub(crate) struct MeshPickTlas {
    /// [`crate::SceneGraph`] version at the time this TLAS was built.
    graph_version: u64,
    /// Mesh indices ordered by 30-bit Morton code of world AABB centroid.
    order: Vec<u32>,
    /// World AABB per leaf slot, parallel to `order` (so leaf tests stay contiguous in L1).
    slot_bounds: Vec<Aabb>,
    /// Bottom-up binary tree AABBs: leaf chunks at level `0`, root last.
    boxes: Vec<Aabb>,
    /// Start index of each level in `boxes`.
    level_starts: Vec<u32>,
    /// Mesh indices without a finite static world AABB (e.g. active morphs), tested linearly.
    unbounded: Vec<u32>,
    /// Deduplicated parametric primitive meshes (`Cylinder`, `Cone`, `Torus`, `Capsule`) with
    /// their lazily cached BVHs, indexed by `parametric_slot[mesh_idx]`.
    parametric_meshes: Vec<(Geometry, MeshData, Aabb)>,
    /// Per-mesh index into `parametric_meshes`, or `u16::MAX` for analytic/custom/morphed meshes.
    parametric_slot: Vec<u16>,
}

impl MeshPickTlas {
    pub(super) fn build(graph_version: u64, meshes: &[MeshEntry], worlds: &[Mat4]) -> Self {
        let mut bounded: Vec<(u32, Aabb)> = Vec::with_capacity(meshes.len());
        let mut unbounded = Vec::new();
        let mut parametric_meshes: Vec<(Geometry, MeshData, Aabb)> = Vec::new();
        let mut parametric_slot = vec![u16::MAX; meshes.len()];
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);

        for (i, entry) in meshes.iter().enumerate() {
            if entry.has_active_morphs() {
                unbounded.push(i as u32);
                continue;
            }
            let Some(local_aabb) = entry.geometry.local_aabb() else {
                unbounded.push(i as u32);
                continue;
            };
            if matches!(
                entry.geometry,
                Geometry::Cylinder { .. }
                    | Geometry::Cone { .. }
                    | Geometry::Torus { .. }
                    | Geometry::Capsule { .. }
            ) {
                if let Some(pos) = parametric_meshes
                    .iter()
                    .position(|(g, _, _)| g == &entry.geometry)
                {
                    if pos < usize::from(u16::MAX) {
                        parametric_slot[i] = pos as u16;
                    }
                } else if parametric_meshes.len() < usize::from(u16::MAX) {
                    let slot = parametric_meshes.len() as u16;
                    parametric_meshes.push((
                        entry.geometry.clone(),
                        entry.geometry.to_mesh_data(),
                        local_aabb,
                    ));
                    parametric_slot[i] = slot;
                }
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let wb = transform_aabb(local_aabb, world);
            if !wb.min.is_finite() || !wb.max.is_finite() {
                unbounded.push(i as u32);
                continue;
            }
            let c = (wb.min + wb.max) * 0.5;
            lo = lo.min(c);
            hi = hi.max(c);
            bounded.push((i as u32, wb));
        }

        if bounded.is_empty() {
            return Self {
                graph_version,
                order: Vec::new(),
                slot_bounds: Vec::new(),
                boxes: Vec::new(),
                level_starts: Vec::new(),
                unbounded,
                parametric_meshes,
                parametric_slot,
            };
        }

        let inv_extent = 1023.0 / (hi - lo).max_element().max(1e-20);
        let mut keys: Vec<u64> = bounded
            .iter()
            .enumerate()
            .map(|(bi, &(_, wb))| {
                let q = (((wb.min + wb.max) * 0.5 - lo) * inv_extent)
                    .clamp(Vec3::ZERO, Vec3::splat(1023.0));
                let code = spread_bits(q.x as u32)
                    | (spread_bits(q.y as u32) << 1)
                    | (spread_bits(q.z as u32) << 2);
                (u64::from(code) << 32) | (bi as u64)
            })
            .collect();
        keys.sort_unstable();

        let mut order = Vec::with_capacity(bounded.len());
        let mut slot_bounds = Vec::with_capacity(bounded.len());
        for key in &keys {
            let (mesh_idx, wb) = bounded[*key as u32 as usize];
            order.push(mesh_idx);
            slot_bounds.push(wb);
        }

        let chunk_count = order.len().div_ceil(CHUNK);
        let mut boxes = Vec::with_capacity(chunk_count * 2);
        for chunk in slot_bounds.chunks(CHUNK) {
            let b = chunk
                .iter()
                .copied()
                .reduce(union_aabb)
                .unwrap_or(ZERO_AABB);
            boxes.push(b);
        }

        let mut level_starts = Vec::with_capacity(16);
        level_starts.push(0_u32);
        let mut level_len = chunk_count;
        while level_len > 1 {
            let start = boxes.len() - level_len;
            for pair in 0..level_len.div_ceil(2) {
                let left = boxes[start + pair * 2];
                let merged = if pair * 2 + 1 < level_len {
                    union_aabb(left, boxes[start + pair * 2 + 1])
                } else {
                    left
                };
                boxes.push(merged);
            }
            level_starts.push((start + level_len) as u32);
            level_len = level_len.div_ceil(2);
        }

        Self {
            graph_version,
            order,
            slot_bounds,
            boxes,
            level_starts,
            unbounded,
            parametric_meshes,
            parametric_slot,
        }
    }

    #[inline]
    pub(super) fn graph_version(&self) -> u64 {
        self.graph_version
    }

    #[inline]
    fn node_aabb(&self, level: usize, index: usize) -> Aabb {
        self.boxes[self.level_starts[level] as usize + index]
    }

    #[inline]
    fn level_len(&self, level: usize) -> usize {
        let start = self.level_starts[level] as usize;
        let end = self
            .level_starts
            .get(level + 1)
            .map_or(self.boxes.len(), |s| *s as usize);
        end - start
    }

    fn traverse(&self, ray: &Ray, max_distance: f32, mut test_mesh: impl FnMut(usize, f32) -> f32) {
        let mut nearest = max_distance;

        for &mesh_idx in &self.unbounded {
            nearest = test_mesh(mesh_idx as usize, nearest);
        }

        let Some(top) = self.level_starts.len().checked_sub(1) else {
            return;
        };
        let origin = ray.origin;
        let inv_dir = safe_reciprocal(ray.dir);
        let Some(root_enter) = ray_enters(origin, inv_dir, &self.node_aabb(top, 0), nearest) else {
            return;
        };

        let mut stack = [(0_usize, 0_usize, 0.0_f32); MAX_LEVELS * 2];
        let mut depth = 1;
        stack[0] = (top, 0, root_enter);

        while depth > 0 {
            depth -= 1;
            let (level, index, enter) = stack[depth];
            if enter >= nearest {
                continue;
            }
            if level == 0 {
                let start = index * CHUNK;
                let end = (start + CHUNK).min(self.order.len());
                for slot in start..end {
                    if ray_enters(origin, inv_dir, &self.slot_bounds[slot], nearest).is_some() {
                        nearest = test_mesh(self.order[slot] as usize, nearest);
                    }
                }
                continue;
            }
            let below = self.level_len(level - 1);
            let left = index * 2;
            let left_enter = ray_enters(origin, inv_dir, &self.node_aabb(level - 1, left), nearest);
            let right_enter = (left + 1 < below)
                .then(|| {
                    ray_enters(
                        origin,
                        inv_dir,
                        &self.node_aabb(level - 1, left + 1),
                        nearest,
                    )
                })
                .flatten();
            let mut children = [
                left_enter.map(|t| (level - 1, left, t)),
                right_enter.map(|t| (level - 1, left + 1, t)),
            ];
            if let [Some(a), Some(b)] = children
                && a.2 < b.2
            {
                children.swap(0, 1);
            }
            for child in children.into_iter().flatten() {
                stack[depth] = child;
                depth += 1;
            }
        }
    }
}

impl Scene {
    pub(super) fn pick_meshes_within(
        &self,
        worlds: &[Mat4],
        ray: &Ray,
        max_distance: f32,
        best: &mut Option<RayHit<NodeId>>,
    ) {
        let initial_limit = best.map_or(max_distance, |bh| bh.distance.min(max_distance));

        if self.meshes.len() >= TLAS_MIN_MESHES {
            let graph_version = self.graph.version();
            let tlas = self
                .mesh_pick_tlas
                .get_or_init(|| MeshPickTlas::build(graph_version, &self.meshes, worlds));
            if tlas.graph_version() == graph_version {
                tlas.traverse(ray, initial_limit, |entry_idx, limit| {
                    let entry = &self.meshes[entry_idx];
                    if !entry.pickable || !self.graph.world_visible(entry.node) {
                        return limit;
                    }
                    let world = worlds
                        .get(entry.node.index())
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    let double_sided = entry.is_double_sided();
                    let pslot = tlas
                        .parametric_slot
                        .get(entry_idx)
                        .copied()
                        .unwrap_or(u16::MAX);
                    let candidate = if pslot != u16::MAX {
                        let (_, mesh_data, local_aabb) = &tlas.parametric_meshes[pslot as usize];
                        if !pierces_local_aabb_within(ray, local_aabb, world, limit) {
                            None
                        } else {
                            mesh_data
                                .raycast_world_with_aabb(ray, local_aabb, world, double_sided)
                                .filter(|h| h.distance <= limit)
                                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
                        }
                    } else if entry.has_active_morphs() {
                        raycast_morphed_mesh_entry(entry, world, double_sided, ray, limit)
                    } else {
                        raycast_geometry_entry_within(
                            &entry.geometry,
                            world,
                            double_sided,
                            ray,
                            limit,
                        )
                    };
                    if let Some((distance, normal, uv, face_index)) = candidate
                        && distance <= max_distance
                        && best.is_none_or(|bh| distance < bh.distance)
                    {
                        *best = Some(RayHit {
                            tag: entry.node,
                            distance,
                            point: ray.at(distance),
                            normal,
                            uv,
                            face_index,
                            instance_id: None,
                        });
                        return distance.min(max_distance);
                    }
                    limit
                });
                return;
            }
        }

        let mut limit = initial_limit;
        for entry in &self.meshes {
            if !entry.pickable || !self.graph.world_visible(entry.node) {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let double_sided = entry.is_double_sided();
            let candidate = if entry.has_active_morphs() {
                raycast_morphed_mesh_entry(entry, world, double_sided, ray, limit)
            } else {
                raycast_geometry_entry_within(&entry.geometry, world, double_sided, ray, limit)
            };
            if let Some((distance, normal, uv, face_index)) = candidate
                && distance <= max_distance
                && best.is_none_or(|bh| distance < bh.distance)
            {
                *best = Some(RayHit {
                    tag: entry.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index,
                    instance_id: None,
                });
                limit = distance.min(max_distance);
            }
        }
    }

    /// Traces `ray` up to `max_distance` against all visible opaque (non-transparent,
    /// non-transmissive, non-wireframe, non-shadow-catcher) [`MeshEntry`] and [`crate::LodEntry`]
    /// surfaces, reusing [`MeshPickTlas`] with zero per-frame allocations.
    #[cfg(feature = "dynamic-bounce")]
    pub(crate) fn trace_bounce_surface_within(
        &self,
        ray: &Ray,
        max_distance: f32,
    ) -> Option<BounceSurfaceHit<'_>> {
        if ray.dir.length_squared() < 1e-12 || !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let worlds = self.graph.world_matrices_slice();
        let mut best: Option<BounceSurfaceHit<'_>> = None;

        if self.meshes.len() >= TLAS_MIN_MESHES {
            let graph_version = self.graph.version();
            let tlas = self
                .mesh_pick_tlas
                .get_or_init(|| MeshPickTlas::build(graph_version, &self.meshes, worlds));
            if tlas.graph_version() == graph_version {
                tlas.traverse(ray, max_distance, |entry_idx, limit| {
                    let entry = &self.meshes[entry_idx];
                    if !super::is_mesh_entry_opaque(entry)
                        || entry.material.shadow_catcher
                        || !self.graph.world_visible(entry.node)
                    {
                        return limit;
                    }
                    let world = worlds
                        .get(entry.node.index())
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    let double_sided = entry.is_double_sided();
                    let pslot = tlas
                        .parametric_slot
                        .get(entry_idx)
                        .copied()
                        .unwrap_or(u16::MAX);
                    let candidate = if pslot != u16::MAX {
                        let (_, mesh_data, local_aabb) = &tlas.parametric_meshes[pslot as usize];
                        if !pierces_local_aabb_within(ray, local_aabb, world, limit) {
                            None
                        } else {
                            mesh_data
                                .raycast_world_with_aabb(ray, local_aabb, world, double_sided)
                                .filter(|h| h.distance <= limit)
                                .map(|h| (h.distance, h.normal, h.uv))
                        }
                    } else if entry.has_active_morphs() {
                        raycast_morphed_mesh_entry(entry, world, double_sided, ray, limit)
                            .map(|(d, n, uv, _)| (d, n, uv))
                    } else {
                        raycast_geometry_entry_within(
                            &entry.geometry,
                            world,
                            double_sided,
                            ray,
                            limit,
                        )
                        .map(|(d, n, uv, _)| (d, n, uv))
                    };
                    if let Some((distance, normal, uv)) = candidate
                        && distance <= max_distance
                        && best.is_none_or(|bh| distance < bh.distance)
                    {
                        best = Some(BounceSurfaceHit {
                            node: entry.node,
                            distance,
                            point: ray.at(distance),
                            normal,
                            uv,
                            material: &entry.material,
                        });
                        return distance.min(max_distance);
                    }
                    limit
                });
            }
        } else {
            let mut limit = max_distance;
            for entry in &self.meshes {
                if !super::is_mesh_entry_opaque(entry)
                    || entry.material.shadow_catcher
                    || !self.graph.world_visible(entry.node)
                {
                    continue;
                }
                let world = worlds
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let double_sided = entry.is_double_sided();
                let candidate = if entry.has_active_morphs() {
                    raycast_morphed_mesh_entry(entry, world, double_sided, ray, limit)
                        .map(|(d, n, uv, _)| (d, n, uv))
                } else {
                    raycast_geometry_entry_within(&entry.geometry, world, double_sided, ray, limit)
                        .map(|(d, n, uv, _)| (d, n, uv))
                };
                if let Some((distance, normal, uv)) = candidate
                    && distance <= max_distance
                    && best.is_none_or(|bh| distance < bh.distance)
                {
                    best = Some(BounceSurfaceHit {
                        node: entry.node,
                        distance,
                        point: ray.at(distance),
                        normal,
                        uv,
                        material: &entry.material,
                    });
                    limit = distance.min(max_distance);
                }
            }
        }

        for lod in &self.lods {
            if lod.material.is_transparent()
                || lod.material.is_transmissive()
                || lod.material.wireframe
                || lod.material.shadow_catcher
                || !lod.material.depth_write
                || !self.graph.world_visible(lod.node)
            {
                continue;
            }
            let world = worlds
                .get(lod.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world_pos = world.w_axis.truncate();
            let Some((_, geometry)) = lod.select_level(ray.origin, world_pos) else {
                continue;
            };
            let limit = best.map_or(max_distance, |bh| bh.distance.min(max_distance));
            if let Some((distance, normal, uv, _)) = raycast_geometry_entry_within(
                geometry,
                world,
                lod.material.double_sided,
                ray,
                limit,
            ) && distance <= max_distance
                && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(BounceSurfaceHit {
                    node: lod.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    material: &lod.material,
                });
            }
        }

        best
    }
}

/// Surface intersection result returned by [`Scene::trace_bounce_surface_within`].
#[cfg(feature = "dynamic-bounce")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BounceSurfaceHit<'a> {
    pub(crate) node: NodeId,
    pub(crate) distance: f32,
    pub(crate) point: Vec3,
    pub(crate) normal: Vec3,
    pub(crate) uv: glam::Vec2,
    pub(crate) material: &'a crate::material::StandardMaterial,
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use crate::camera::Ray;
    use crate::geometry::{BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry};
    use crate::material::StandardMaterial;
    use crate::scene::Transform;
    use crate::world::{Mesh, Scene};

    #[test]
    fn mesh_pick_tlas_tracks_mutations_visibility_removals_and_parametric_primitives() {
        let mut scene = Scene::new();
        let mat = StandardMaterial::default();
        let mut nodes = Vec::new();
        for i in 0..48_usize {
            let x = (i % 8) as f32 * 3.0;
            let z = (i / 8) as f32 * 3.0;
            let geom = match i % 4 {
                0 => BoxGeometry::new(1.0, 1.0, 1.0),
                1 => CapsuleGeometry::new(0.4, 0.8, 4, 8),
                2 => CylinderGeometry::new(0.4, 0.4, 1.2, 12),
                _ => ConeGeometry::new(0.5, 1.2, 12),
            };
            let id = scene.add_mesh(Mesh::new(geom, mat).with_transform(
                Transform::from_xyz(x, 0.0, z).with_rotation(Quat::from_rotation_y(i as f32 * 0.2)),
            ));
            nodes.push(id);
        }

        // First pick builds and caches the TLAS over all 48 meshes.
        let ray_to_9 = Ray::new(glam::Vec3::new(3.0, 5.0, 3.0), glam::Vec3::NEG_Y);
        let hit = scene.pick(&ray_to_9).expect("should hit mesh 9 (capsule)");
        assert_eq!(hit.tag, nodes[9]);

        // Hiding node 9 skips it without stale TLAS hits.
        assert!(scene.set_visible(nodes[9], false));
        assert!(scene.pick(&ray_to_9).is_none());
        assert!(scene.set_visible(nodes[9], true));
        assert_eq!(scene.pick(&ray_to_9).map(|h| h.tag), Some(nodes[9]));

        // Moving node 9 invalidates the TLAS and updates pick position.
        if let Some(t) = scene.transform_mut(nodes[9]) {
            t.position = glam::Vec3::new(-10.0, 0.0, -10.0);
        }
        assert!(scene.pick(&ray_to_9).is_none());
        let moved_ray = Ray::new(glam::Vec3::new(-10.0, 5.0, -10.0), glam::Vec3::NEG_Y);
        assert_eq!(scene.pick(&moved_ray).map(|h| h.tag), Some(nodes[9]));

        // Removing node 9 invalidates the TLAS cleanly.
        assert!(scene.remove_node(nodes[9]));
        assert!(scene.pick(&moved_ray).is_none());
    }
}
