//! Lazily cached, buffer-recycling top-level AABB BVH ([`MeshPickTlas`]) over
//! [`super::Scene::meshes`] for `O(log N)` scene picking ([`super::Scene::pick_within`]) and
//! anchor line-of-sight occlusion ([`super::Scene::project_anchor`]) on large mesh-node scenes.

use std::collections::HashMap;
use std::sync::RwLock;

use glam::{Mat4, Vec3};

use super::keyed::NodeAttachment;
use super::{MeshEntry, Scene, raycast_geometry_entry_within, raycast_morphed_mesh_entry};
use crate::camera::Ray;
use crate::geometry::{Geometry, MeshData};
use crate::instanced::radix_sort_morton_keys;
use crate::raycast::{Aabb, RayHit};
use crate::scene::{NodeId, SceneGraph};
use crate::transform_aabb;

/// Minimum [`Scene::meshes`] count before building a [`MeshPickTlas`]. Small scenes stay linear
/// with zero allocation overhead.
pub(super) const TLAS_MIN_MESHES: usize = 32;

/// Meshes per leaf chunk in [`MeshPickTlas`].
const CHUNK: usize = 16;

/// Maximum consecutive incremental refits before refreshing Morton spatial clustering.
const MAX_INCREMENTAL_REFITS: u32 = 64;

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

/// Bit-exact `O(1)` hash key for deduplicating parametric primitive [`Geometry`] variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ParametricKey {
    Cylinder {
        rt: u32,
        rb: u32,
        h: u32,
        seg: u32,
        open: bool,
    },
    Cone {
        r: u32,
        h: u32,
        seg: u32,
        open: bool,
    },
    Torus {
        r: u32,
        tube: u32,
        rad: u32,
        tub: u32,
    },
    Capsule {
        r: u32,
        len: u32,
        cap: u32,
        rad: u32,
    },
}

impl ParametricKey {
    #[inline]
    fn from_geometry(geometry: &Geometry) -> Option<Self> {
        match *geometry {
            Geometry::Cylinder {
                radius_top,
                radius_bottom,
                height,
                radial_segments,
                open_ended,
            } => Some(Self::Cylinder {
                rt: radius_top.to_bits(),
                rb: radius_bottom.to_bits(),
                h: height.to_bits(),
                seg: radial_segments,
                open: open_ended,
            }),
            Geometry::Cone {
                radius,
                height,
                radial_segments,
                open_ended,
            } => Some(Self::Cone {
                r: radius.to_bits(),
                h: height.to_bits(),
                seg: radial_segments,
                open: open_ended,
            }),
            Geometry::Torus {
                radius,
                tube,
                radial_segments,
                tubular_segments,
            } => Some(Self::Torus {
                r: radius.to_bits(),
                tube: tube.to_bits(),
                rad: radial_segments,
                tub: tubular_segments,
            }),
            Geometry::Capsule {
                radius,
                length,
                cap_segments,
                radial_segments,
            } => Some(Self::Capsule {
                r: radius.to_bits(),
                len: length.to_bits(),
                cap: cap_segments,
                rad: radial_segments,
            }),
            _ => None,
        }
    }
}

/// Thread-safe, buffer-recycling holder for [`MeshPickTlas`] on [`Scene`].
///
/// Unlike a one-shot `OnceLock`, mutations through [`crate::NodeMut`] or [`Scene::transform_mut`]
/// never poison picking into a permanent `O(N)` fallback: stale revisions refresh in place in
/// `O(N)` using 3-pass 10-bit radix sort while reusing all existing heap allocations and cached
/// parametric primitive BVHs.
#[derive(Debug, Default)]
pub(crate) struct MeshPickTlasSlot {
    inner: RwLock<MeshPickTlas>,
}

impl Clone for MeshPickTlasSlot {
    fn clone(&self) -> Self {
        let cloned = self.inner.read().map(|g| g.clone()).unwrap_or_default();
        Self {
            inner: RwLock::new(cloned),
        }
    }
}

impl MeshPickTlasSlot {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clear(&self) {
        if let Ok(mut guard) = self.inner.write() {
            guard.clear_all();
        }
    }

    pub(super) fn with_valid<R>(
        &self,
        graph: &SceneGraph,
        node_attachments: &[Option<NodeAttachment>],
        meshes_revision: u64,
        meshes: &[MeshEntry],
        worlds: &[Mat4],
        f: impl FnOnce(&MeshPickTlas) -> R,
    ) -> Option<R> {
        let graph_version = graph.version();
        if let Ok(read_guard) = self.inner.read()
            && read_guard.is_valid(graph_version, meshes_revision, meshes.len())
        {
            return Some(f(&read_guard));
        }
        if let Ok(mut write_guard) = self.inner.write() {
            if !write_guard.is_valid(graph_version, meshes_revision, meshes.len()) {
                write_guard.refresh_in_place(
                    graph,
                    node_attachments,
                    meshes_revision,
                    meshes,
                    worlds,
                );
            }
            return Some(f(&write_guard));
        }
        None
    }
}

/// Morton-sorted bottom-up binary AABB BVH over a scene's [`MeshEntry`] list.
#[derive(Clone, Debug, Default)]
pub(crate) struct MeshPickTlas {
    built: bool,
    graph_version: u64,
    meshes_revision: u64,
    mesh_count: usize,
    refit_count: u32,
    bounded: Vec<(u32, Aabb)>,
    keys: Vec<u64>,
    keys_scratch: Vec<u64>,
    /// Mesh indices ordered by 30-bit Morton code of world AABB centroid.
    order: Vec<u32>,
    /// Reverse lookup `mesh_idx -> slot in order/slot_bounds` (`u32::MAX` if unbounded).
    mesh_to_slot: Vec<u32>,
    /// Scratch buffer of dirty level-0 chunk indices for incremental refits.
    dirty_chunks: Vec<u32>,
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
    pub(super) parametric_meshes: Vec<(MeshData, Aabb)>,
    parametric_lookup: HashMap<ParametricKey, u16>,
    /// Per-mesh index into `parametric_meshes`, or `u16::MAX` for analytic/custom/morphed meshes.
    pub(super) parametric_slot: Vec<u16>,
}

impl MeshPickTlas {
    #[inline]
    fn is_valid(&self, graph_version: u64, meshes_revision: u64, mesh_count: usize) -> bool {
        self.built
            && self.graph_version == graph_version
            && self.meshes_revision == meshes_revision
            && self.mesh_count == mesh_count
    }

    fn clear_all(&mut self) {
        self.built = false;
        self.refit_count = 0;
        self.bounded.clear();
        self.keys.clear();
        self.keys_scratch.clear();
        self.order.clear();
        self.mesh_to_slot.clear();
        self.dirty_chunks.clear();
        self.slot_bounds.clear();
        self.boxes.clear();
        self.level_starts.clear();
        self.unbounded.clear();
        self.parametric_meshes.clear();
        self.parametric_lookup.clear();
        self.parametric_slot.clear();
    }

    fn refresh_in_place(
        &mut self,
        graph: &SceneGraph,
        node_attachments: &[Option<NodeAttachment>],
        meshes_revision: u64,
        meshes: &[MeshEntry],
        worlds: &[Mat4],
    ) {
        let graph_version = graph.version();
        let topology_changed = !self.built
            || self.meshes_revision != meshes_revision
            || self.mesh_count != meshes.len();

        if !topology_changed
            && self.refit_count < MAX_INCREMENTAL_REFITS
            && !self.level_starts.is_empty()
            && let Some(dirty_entries) = graph.dirty_roots_since(self.graph_version)
            && !dirty_entries.is_empty()
            && dirty_entries.len() * 10 <= meshes.len()
            && self.try_refit_in_place(graph, node_attachments, meshes, worlds, dirty_entries)
        {
            self.graph_version = graph_version;
            self.refit_count += 1;
            return;
        }

        self.rebuild_in_place(graph_version, meshes_revision, meshes, worlds);
    }

    fn try_refit_in_place(
        &mut self,
        graph: &SceneGraph,
        node_attachments: &[Option<NodeAttachment>],
        meshes: &[MeshEntry],
        worlds: &[Mat4],
        dirty_entries: &[(u64, u32)],
    ) -> bool {
        let chunk_count = self.level_len(0);
        let max_dirty_chunks = (chunk_count / 4).max(4);
        self.dirty_chunks.clear();

        let mut aborted = false;
        for &(_, root_slot) in dirty_entries {
            let ok = graph.for_each_slot_in_subtree(root_slot as usize, |slot_idx| {
                let Some(Some(NodeAttachment::Mesh(mesh_idx))) = node_attachments.get(slot_idx)
                else {
                    return true;
                };
                let mesh_idx = *mesh_idx;
                let Some(&tlas_slot) = self.mesh_to_slot.get(mesh_idx) else {
                    aborted = true;
                    return false;
                };
                let entry = &meshes[mesh_idx];
                if entry.has_active_morphs() {
                    return tlas_slot == u32::MAX;
                }
                let Some(local_aabb) = entry.geometry.local_aabb() else {
                    return tlas_slot == u32::MAX;
                };
                if tlas_slot == u32::MAX {
                    aborted = true;
                    return false;
                }
                let world = worlds.get(slot_idx).copied().unwrap_or(Mat4::IDENTITY);
                let wb = transform_aabb(local_aabb, world);
                if !wb.min.is_finite() || !wb.max.is_finite() {
                    aborted = true;
                    return false;
                }
                self.slot_bounds[tlas_slot as usize] = wb;
                let chunk_idx = tlas_slot / (CHUNK as u32);
                if self.dirty_chunks.last().copied() != Some(chunk_idx) {
                    self.dirty_chunks.push(chunk_idx);
                    if self.dirty_chunks.len() > max_dirty_chunks {
                        aborted = true;
                        return false;
                    }
                }
                true
            });
            if !ok || aborted {
                return false;
            }
        }

        if self.dirty_chunks.is_empty() {
            return true;
        }
        if self.dirty_chunks.len() > 1 {
            self.dirty_chunks.sort_unstable();
            self.dirty_chunks.dedup();
        }

        let num_levels = self.level_starts.len();
        for ci in 0..self.dirty_chunks.len() {
            let chunk_idx = self.dirty_chunks[ci] as usize;
            let start = chunk_idx * CHUNK;
            let end = (start + CHUNK).min(self.slot_bounds.len());
            let new_leaf_box = self.slot_bounds[start..end]
                .iter()
                .copied()
                .reduce(union_aabb)
                .unwrap_or(ZERO_AABB);
            if self.boxes[chunk_idx] == new_leaf_box {
                continue;
            }
            self.boxes[chunk_idx] = new_leaf_box;

            let mut cur = chunk_idx;
            for level in 1..num_levels {
                let below_start = self.level_starts[level - 1] as usize;
                let below_len = self.level_len(level - 1);
                let parent = cur / 2;
                let left_idx = parent * 2;
                let left_box = self.boxes[below_start + left_idx];
                let merged = if left_idx + 1 < below_len {
                    union_aabb(left_box, self.boxes[below_start + left_idx + 1])
                } else {
                    left_box
                };
                let dst = self.level_starts[level] as usize + parent;
                if self.boxes[dst] == merged {
                    break;
                }
                self.boxes[dst] = merged;
                cur = parent;
            }
        }

        true
    }

    fn rebuild_in_place(
        &mut self,
        graph_version: u64,
        meshes_revision: u64,
        meshes: &[MeshEntry],
        worlds: &[Mat4],
    ) {
        let topology_changed = !self.built
            || self.meshes_revision != meshes_revision
            || self.mesh_count != meshes.len();

        self.built = true;
        self.refit_count = 0;
        self.graph_version = graph_version;
        self.meshes_revision = meshes_revision;
        self.mesh_count = meshes.len();

        self.bounded.clear();
        self.bounded.reserve(meshes.len());
        self.unbounded.clear();

        if topology_changed {
            self.parametric_slot.clear();
            self.parametric_slot.resize(meshes.len(), u16::MAX);
        }

        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);

        for (i, entry) in meshes.iter().enumerate() {
            if entry.has_active_morphs() {
                self.unbounded.push(i as u32);
                continue;
            }
            let Some(local_aabb) = entry.geometry.local_aabb() else {
                self.unbounded.push(i as u32);
                continue;
            };
            if topology_changed && let Some(pkey) = ParametricKey::from_geometry(&entry.geometry) {
                if let Some(&slot) = self.parametric_lookup.get(&pkey) {
                    self.parametric_slot[i] = slot;
                } else if self.parametric_meshes.len() < usize::from(u16::MAX) {
                    let slot = self.parametric_meshes.len() as u16;
                    let data = entry.geometry.to_mesh_data();
                    let _ = data.local_aabb();
                    self.parametric_meshes.push((data, local_aabb));
                    self.parametric_lookup.insert(pkey, slot);
                    self.parametric_slot[i] = slot;
                }
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let wb = transform_aabb(local_aabb, world);
            if !wb.min.is_finite() || !wb.max.is_finite() {
                self.unbounded.push(i as u32);
                continue;
            }
            let c = (wb.min + wb.max) * 0.5;
            lo = lo.min(c);
            hi = hi.max(c);
            self.bounded.push((i as u32, wb));
        }

        self.order.clear();
        self.mesh_to_slot.clear();
        self.mesh_to_slot.resize(meshes.len(), u32::MAX);
        self.slot_bounds.clear();
        self.boxes.clear();
        self.level_starts.clear();

        if self.bounded.is_empty() {
            return;
        }

        let inv_extent = 1023.0 / (hi - lo).max_element().max(1e-20);
        self.keys.clear();
        self.keys
            .extend(self.bounded.iter().enumerate().map(|(bi, &(_, wb))| {
                let q = (((wb.min + wb.max) * 0.5 - lo) * inv_extent)
                    .clamp(Vec3::ZERO, Vec3::splat(1023.0));
                let code = spread_bits(q.x as u32)
                    | (spread_bits(q.y as u32) << 1)
                    | (spread_bits(q.z as u32) << 2);
                (u64::from(code) << 32) | (bi as u64)
            }));
        radix_sort_morton_keys(&mut self.keys, &mut self.keys_scratch);

        self.order.reserve(self.bounded.len());
        self.slot_bounds.reserve(self.bounded.len());
        for (slot, &key) in self.keys.iter().enumerate() {
            let (mesh_idx, wb) = self.bounded[key as u32 as usize];
            self.order.push(mesh_idx);
            self.slot_bounds.push(wb);
            self.mesh_to_slot[mesh_idx as usize] = slot as u32;
        }

        let chunk_count = self.order.len().div_ceil(CHUNK);
        self.boxes.reserve(chunk_count * 2);
        for chunk in self.slot_bounds.chunks(CHUNK) {
            let b = chunk
                .iter()
                .copied()
                .reduce(union_aabb)
                .unwrap_or(ZERO_AABB);
            self.boxes.push(b);
        }

        self.level_starts.push(0_u32);
        let mut level_len = chunk_count;
        while level_len > 1 {
            let start = self.boxes.len() - level_len;
            for pair in 0..level_len.div_ceil(2) {
                let left = self.boxes[start + pair * 2];
                let merged = if pair * 2 + 1 < level_len {
                    union_aabb(left, self.boxes[start + pair * 2 + 1])
                } else {
                    left
                };
                self.boxes.push(merged);
            }
            self.level_starts.push((start + level_len) as u32);
            level_len = level_len.div_ceil(2);
        }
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

    /// Early-exit any-hit traversal returning `true` on the first mesh for which `occludes(idx)`
    /// reports an intersection closer than `cutoff`.
    pub(super) fn traverse_any(
        &self,
        ray: &Ray,
        cutoff: f32,
        mut occludes: impl FnMut(usize) -> bool,
    ) -> bool {
        for &mesh_idx in &self.unbounded {
            if occludes(mesh_idx as usize) {
                return true;
            }
        }

        let Some(top) = self.level_starts.len().checked_sub(1) else {
            return false;
        };
        let origin = ray.origin;
        let inv_dir = safe_reciprocal(ray.dir);
        let Some(root_enter) = ray_enters(origin, inv_dir, &self.node_aabb(top, 0), cutoff) else {
            return false;
        };

        let mut stack = [(0_usize, 0_usize, 0.0_f32); MAX_LEVELS * 2];
        let mut depth = 1;
        stack[0] = (top, 0, root_enter);

        while depth > 0 {
            depth -= 1;
            let (level, index, enter) = stack[depth];
            if enter >= cutoff {
                continue;
            }
            if level == 0 {
                let start = index * CHUNK;
                let end = (start + CHUNK).min(self.order.len());
                for slot in start..end {
                    if ray_enters(origin, inv_dir, &self.slot_bounds[slot], cutoff).is_some()
                        && occludes(self.order[slot] as usize)
                    {
                        return true;
                    }
                }
                continue;
            }
            let below = self.level_len(level - 1);
            let left = index * 2;
            let left_enter = ray_enters(origin, inv_dir, &self.node_aabb(level - 1, left), cutoff);
            let right_enter = (left + 1 < below)
                .then(|| {
                    ray_enters(
                        origin,
                        inv_dir,
                        &self.node_aabb(level - 1, left + 1),
                        cutoff,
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
        false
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
            let meshes_revision = self.meshes_tlas_revision;
            let used_tlas = self.mesh_pick_tlas.with_valid(
                &self.graph,
                &self.node_attachments,
                meshes_revision,
                &self.meshes,
                worlds,
                |tlas| {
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
                            let (mesh_data, local_aabb) = &tlas.parametric_meshes[pslot as usize];
                            mesh_data
                                .raycast_world_within(ray, local_aabb, world, double_sided, limit)
                                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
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
                },
            );
            if used_tlas.is_some() {
                return;
            }
        }

        let mut limit = initial_limit;
        for entry in self.meshes.iter() {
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

        let mut used_tlas = false;
        if self.meshes.len() >= TLAS_MIN_MESHES {
            let meshes_revision = self.meshes_tlas_revision;
            used_tlas = self
                .mesh_pick_tlas
                .with_valid(
                    &self.graph,
                    &self.node_attachments,
                    meshes_revision,
                    &self.meshes,
                    worlds,
                    |tlas| {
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
                                let (mesh_data, local_aabb) =
                                    &tlas.parametric_meshes[pslot as usize];
                                mesh_data
                                    .raycast_world_within(
                                        ray,
                                        local_aabb,
                                        world,
                                        double_sided,
                                        limit,
                                    )
                                    .map(|h| (h.distance, h.normal, h.uv))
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
                    },
                )
                .is_some();
        }
        if !used_tlas {
            let mut limit = max_distance;
            for entry in self.meshes.iter() {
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
    fn mesh_pick_tlas_tracks_mutations_nodemut_visibility_removals_and_parametric_primitives() {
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
            let _ = scene.bind_key(("m", i), id);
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

        // Moving node 9 via NodeMut::set_xyz refreshes the TLAS in place without degrading to O(N).
        scene
            .node_mut(("m", 9_usize))
            .expect("node 9")
            .set_xyz(-10.0, 0.0, -10.0);
        assert!(scene.pick(&ray_to_9).is_none());
        let moved_ray = Ray::new(glam::Vec3::new(-10.0, 5.0, -10.0), glam::Vec3::NEG_Y);
        assert_eq!(scene.pick(&moved_ray).map(|h| h.tag), Some(nodes[9]));

        // Removing node 9 invalidates the TLAS cleanly.
        assert!(scene.remove_node(nodes[9]));
        assert!(scene.pick(&moved_ray).is_none());
    }

    #[test]
    fn tlas_accelerates_anchor_occlusion_and_preserves_world_cache_on_unchanged_keyed_sync() {
        use crate::camera::PerspectiveCamera;

        let mut scene = Scene::new();
        let mat = StandardMaterial::default();
        for i in 0..40_usize {
            let x = ((i % 8) as f32 - 3.5) * 2.0;
            let z = -4.0 - (i / 8) as f32 * 2.0;
            scene
                .upsert_mesh(("grid", i), BoxGeometry::cube(0.8), mat)
                .set_xyz(x, 0.0, z);
        }
        let target = scene
            .upsert_mesh("target", CapsuleGeometry::new(0.4, 0.8, 4, 8), mat)
            .set_xyz(0.0, 0.0, -6.0)
            .id();
        let blocker = scene
            .upsert_mesh("blocker", CylinderGeometry::uniform(1.2, 2.0, 12), mat)
            .set_xyz(0.0, 0.0, -3.0)
            .id();

        let cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.1, 100.0)
            .look_at(
                glam::Vec3::new(0.0, 0.0, 2.0),
                glam::Vec3::new(0.0, 0.0, -6.0),
            )
            .into_camera();

        // Blocked by opaque cylinder at z = -3.
        let p_occ = scene
            .project_node_anchor(&cam, target, glam::Vec3::ZERO, 1280.0, 720.0)
            .expect("projected");
        assert!(p_occ.occluded);

        // Switching blocker material to glass via NodeMut makes target unoccluded without rebuilding TLAS.
        scene
            .node_mut("blocker")
            .expect("blocker")
            .set_material(StandardMaterial::glass(0x88ccff, 0.35));
        let p_glass = scene
            .project_node_anchor(&cam, target, glam::Vec3::ZERO, 1280.0, 720.0)
            .expect("projected through glass");
        assert!(!p_glass.occluded);

        // Re-running an unchanged keyed upsert sync keeps cached world matrices intact.
        let _ = scene.graph().world_matrices_slice();
        let v_before = scene.graph().version();
        for i in 0..40_usize {
            let x = ((i % 8) as f32 - 3.5) * 2.0;
            let z = -4.0 - (i / 8) as f32 * 2.0;
            scene
                .upsert_mesh(("grid", i), BoxGeometry::cube(0.8), mat)
                .set_xyz(x, 0.0, z);
        }
        assert_eq!(scene.graph().version(), v_before);
        assert!(scene.graph().has_cached_world_matrices());
        let _ = blocker;
    }

    #[test]
    fn incremental_tlas_refit_tracks_moved_parent_groups_and_rebuilds_after_refit_cap() {
        let mut scene = Scene::new();
        let mat = StandardMaterial::default();
        let parent = scene.add_group("mover_group", Transform::from_xyz(0.0, 0.0, 0.0));
        let child = scene.add_mesh_to(
            parent,
            Mesh::new(BoxGeometry::cube(1.0), mat).with_xyz(0.0, 0.0, 0.0),
        );
        for i in 0..48_usize {
            let x = 10.0 + (i % 8) as f32 * 3.0;
            let z = (i / 8) as f32 * 3.0;
            scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), mat).with_xyz(x, 0.0, z));
        }

        let ray_origin = |x: f32| Ray::new(glam::Vec3::new(x, 5.0, 0.0), glam::Vec3::NEG_Y);
        assert_eq!(scene.pick(&ray_origin(0.0)).map(|h| h.tag), Some(child));

        // Move parent group across 70 consecutive frames (> MAX_INCREMENTAL_REFITS = 64) to exercise
        // both incremental refit and periodic Morton rebuild fallback.
        for step in 1..=70_u32 {
            let x = -(step as f32) * 2.0;
            if let Some(tf) = scene.transform_mut(parent) {
                tf.position.x = x;
            }
            assert!(scene.pick(&ray_origin(x + 2.0)).is_none());
            assert_eq!(scene.pick(&ray_origin(x)).map(|h| h.tag), Some(child));
        }
    }
}
