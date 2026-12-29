//! [`InstancedMesh`]: many copies of one geometry and material held by a single scene node
//! (the `THREE.InstancedMesh` analogue), with the [`InstanceBvh`] that culls and picks them.
//!
//! A scatter of tens of thousands of props costs one node in the [`crate::SceneGraph`] instead
//! of one node per prop. Each instance has a local matrix and an optional color tint; writes are
//! recorded per chunk of instances so a renderer re-uploads only what changed.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use glam::{Mat4, Vec3};

use crate::cull::{Frustum, transform_aabb};
use crate::geometry::Geometry;
use crate::lod::LodLevel;
use crate::material::StandardMaterial;
use crate::raycast::Aabb;
use crate::scene::Transform;

/// Source of [`InstanceBvh::id`]: every build gets an id no other build has.
static NEXT_INDEX_ID: AtomicU64 = AtomicU64::new(1);

const ZERO_AABB: Aabb = Aabb {
    min: Vec3::ZERO,
    max: Vec3::ZERO,
};

/// Many instances of one [`Geometry`] and [`StandardMaterial`] attached to a single scene node.
///
/// Instance matrices are local to the node, so moving the node moves every instance (a renderer
/// then re-uploads all of them, where a write to one instance re-uploads its chunk). Add one
/// with [`crate::Scene::add_instanced_mesh`] or [`crate::Scene::upsert_instanced_mesh`], then
/// place instances with [`Self::set_matrix_at`] or [`Self::set_transform_at`].
///
/// The renderer draws instances as position, rotation and scale, like every other mesh: shear
/// in an instance matrix (or introduced by a non-uniformly scaled, rotated parent) is dropped.
/// A translucent material is sorted against the rest of the scene as one object, which
/// [`Self::render_order`] overrides. Among themselves only the instances of a mesh with levels of
/// detail are sorted: farthest first, or nearest first if [`StandardMaterial::depth_write`] is set,
/// so that each hides what is behind it and all of them fade as one.
/// [`StandardMaterial::wireframe`] is not drawn, and the instances are lit by the scene environment,
/// never by a [`crate::CubeCamera`] probe.
#[derive(Debug)]
pub struct InstancedMesh {
    /// Label of the scene node this mesh is attached to.
    pub name: String,
    /// Surface material shared by every instance.
    pub material: StandardMaterial,
    /// Whether [`crate::Scene::pick`] tests the instances (default `true`).
    pub pickable: bool,
    /// Whether the instances cast shadows (default `true`).
    pub cast_shadow: bool,
    /// Whether the instances receive shadows (default `true`).
    pub receive_shadow: bool,
    /// Whether instances outside the view are skipped, a chunk at a time (default `true`).
    pub frustum_culled: bool,
    /// Whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw the instances
    /// (default `true`).
    pub reflect_in_mirrors: bool,
    /// Translucent draws with a lower number are drawn before all with a higher one, however far away
    /// they are (default `0`, as everything else that is translucent). Opaque materials ignore it.
    pub render_order: i32,
    geometry: Geometry,
    lod_levels: Vec<LodLevel>,
    geometry_aabb: Aabb,
    matrices: Vec<Mat4>,
    colors: Vec<[f32; 3]>,
    version: u64,
    writes_since_index: usize,
    index: OnceLock<InstanceBvh>,
    /// The last index that was dropped, kept so the next build reuses its allocations.
    spare: Mutex<Option<InstanceBvh>>,
    pick_geometry: OnceLock<Geometry>,
}

impl Clone for InstancedMesh {
    /// Clones the instances. The clone builds its own [`InstanceBvh`], so a renderer never
    /// mistakes one mesh's uploaded instances for the other's once they diverge.
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            material: self.material,
            pickable: self.pickable,
            cast_shadow: self.cast_shadow,
            receive_shadow: self.receive_shadow,
            frustum_culled: self.frustum_culled,
            reflect_in_mirrors: self.reflect_in_mirrors,
            render_order: self.render_order,
            geometry: self.geometry.clone(),
            lod_levels: self.lod_levels.clone(),
            geometry_aabb: self.geometry_aabb,
            matrices: self.matrices.clone(),
            colors: self.colors.clone(),
            version: self.version,
            writes_since_index: 0,
            index: OnceLock::new(),
            spare: Mutex::new(None),
            pick_geometry: OnceLock::new(),
        }
    }
}

impl InstancedMesh {
    /// Creates `count` instances of `geometry`, all at the node's origin until they are placed.
    pub fn new(
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
        count: usize,
    ) -> Self {
        let geometry = geometry.into();
        Self {
            name: String::from("InstancedMesh"),
            material: material.into(),
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
            render_order: 0,
            geometry_aabb: geometry.local_aabb().unwrap_or(ZERO_AABB),
            geometry,
            lod_levels: Vec::new(),
            matrices: vec![Mat4::IDENTITY; count],
            colors: Vec::new(),
            version: 0,
            writes_since_index: 0,
            index: OnceLock::new(),
            spare: Mutex::new(None),
            pick_geometry: OnceLock::new(),
        }
    }

    /// Creates one instance per local matrix in `matrices`.
    pub fn from_matrices(
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
        matrices: impl IntoIterator<Item = Mat4>,
    ) -> Self {
        let mut mesh = Self::new(geometry, material, 0);
        mesh.matrices = matrices.into_iter().collect();
        mesh
    }

    /// Creates one instance per local [`Transform`] in `transforms`.
    pub fn from_transforms(
        geometry: impl Into<Geometry>,
        material: impl Into<StandardMaterial>,
        transforms: impl IntoIterator<Item = Transform>,
    ) -> Self {
        Self::from_matrices(
            geometry,
            material,
            transforms.into_iter().map(|t| t.local_matrix()),
        )
    }

    /// Sets the label of the scene node.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Sets whether [`crate::Scene::pick`] tests the instances.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Sets whether the instances cast shadows.
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Sets whether the instances receive shadows.
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Sets whether instances outside the view are skipped.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Sets whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw the
    /// instances (default `true`).
    #[must_use]
    pub fn with_reflect_in_mirrors(mut self, reflect_in_mirrors: bool) -> Self {
        self.reflect_in_mirrors = reflect_in_mirrors;
        self
    }

    /// Sets when the instances are drawn among all that is translucent: see [`Self::render_order`].
    #[must_use]
    pub fn with_render_order(mut self, render_order: i32) -> Self {
        self.render_order = render_order;
        self
    }

    /// Bytes the instances and their spatial indices occupy.
    pub(crate) fn heap_bytes(&self) -> (usize, usize) {
        let spare = (self.spare.lock().ok())
            .and_then(|spare| spare.as_ref().map(InstanceBvh::heap_bytes))
            .unwrap_or(0);
        (
            self.matrices.capacity() * size_of::<Mat4>()
                + self.colors.capacity() * size_of::<[f32; 3]>(),
            self.index.get().map_or(0, InstanceBvh::heap_bytes) + spare,
        )
    }

    /// Geometry every instance draws.
    #[inline]
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// Replaces the geometry every instance draws.
    ///
    /// Equal geometry changes nothing that is drawn, but its handle is still taken over, so
    /// meshes that turn out to be the same can be made to share one [`crate::MeshData`].
    pub fn set_geometry(&mut self, geometry: impl Into<Geometry>) {
        let geometry = geometry.into();
        let equal = geometry == self.geometry;
        self.geometry = geometry;
        if equal {
            return;
        }
        self.recompute_geometry_aabb();
        self.pick_geometry.take();
        self.version += 1;
        self.drop_index();
    }

    /// Number of instances.
    #[inline]
    pub fn instance_count(&self) -> usize {
        self.matrices.len()
    }

    /// Grows or shrinks to `count` instances. Existing instances keep their matrix and tint;
    /// new ones start at the node's origin, untinted.
    pub fn set_instance_count(&mut self, count: usize) {
        if count == self.matrices.len() {
            return;
        }
        self.matrices.resize(count, Mat4::IDENTITY);
        if !self.colors.is_empty() {
            self.colors.resize(count, [1.0; 3]);
        }
        self.version += 1;
        self.drop_index();
    }

    /// Local matrix of every instance.
    #[inline]
    pub fn matrices(&self) -> &[Mat4] {
        &self.matrices
    }

    /// Local matrix of instance `index`.
    #[inline]
    pub fn matrix_at(&self, index: usize) -> Option<Mat4> {
        self.matrices.get(index).copied()
    }

    /// Sets the local matrix of instance `index`. Returns `false` when `index` is out of range.
    ///
    /// Writing the matrix an instance already has records no change, so a builder can re-state
    /// a whole scatter every frame without re-uploading it. Each write that does move an
    /// instance refits the bounds of its chunk: to move every instance, use
    /// [`Self::update_matrices`], which skips that work.
    pub fn set_matrix_at(&mut self, index: usize, matrix: Mat4) -> bool {
        let Some(slot) = self.matrices.get_mut(index) else {
            return false;
        };
        if *slot == matrix {
            return true;
        }
        *slot = matrix;
        self.version += 1;
        if self.index.get().is_none() {
            return true;
        }
        self.writes_since_index += 1;
        if self.writes_since_index >= self.matrices.len() {
            // As many writes as there are instances: they may have left their chunks, whose
            // bounds then overlap and cull or pick poorly. Order them afresh.
            self.drop_index();
        } else if let Some(bvh) = self.index.get_mut() {
            let aabb = instance_aabb(self.geometry_aabb, matrix);
            bvh.refit(index, aabb, self.version);
        }
        true
    }

    /// Sets the local [`Transform`] of instance `index` (see [`Self::set_matrix_at`]).
    #[inline]
    pub fn set_transform_at(&mut self, index: usize, transform: Transform) -> bool {
        self.set_matrix_at(index, transform.local_matrix())
    }

    /// Rewrites every instance matrix through `update(index, &mut matrix)`: the way to animate
    /// all instances at once. The spatial index is rebuilt on its next use, in the allocations
    /// of the one it replaces.
    pub fn update_matrices(&mut self, mut update: impl FnMut(usize, &mut Mat4)) {
        for (i, matrix) in self.matrices.iter_mut().enumerate() {
            update(i, matrix);
        }
        self.version += 1;
        self.drop_index();
    }

    /// Rewrites every instance matrix through `update(index, &mut matrix)` and refits the
    /// existing [`InstanceBvh`] chunk AABBs in place without re-sorting instances or changing
    /// [`InstanceBvh::id`].
    ///
    /// Prefer this over [`Self::update_matrices`] when animating instances that stay near their
    /// original neighbours (e.g. bobbing, swaying, or rotating props): it avoids the `O(N log N)`
    /// Morton sort while keeping chunk bounds exact and marking every chunk dirty for upload.
    /// Call [`Self::rebuild_spatial_index`] if instances drift far enough that chunks overlap.
    pub fn refit_matrices(&mut self, mut update: impl FnMut(usize, &mut Mat4)) {
        for (i, matrix) in self.matrices.iter_mut().enumerate() {
            update(i, matrix);
        }
        self.version += 1;
        if let Some(bvh) = self.index.get_mut()
            && !bvh.refit_all(self.geometry_aabb, &self.matrices, self.version)
        {
            self.drop_index();
        }
    }

    /// **Linear** RGB tint of every instance, or `None` while no instance has been tinted.
    #[inline]
    pub fn colors(&self) -> Option<&[[f32; 3]]> {
        (!self.colors.is_empty()).then_some(self.colors.as_slice())
    }

    /// **Linear** RGB tint of instance `index` (white when untinted).
    #[inline]
    pub fn color_at(&self, index: usize) -> Option<[f32; 3]> {
        if index >= self.matrices.len() {
            return None;
        }
        Some(self.colors.get(index).copied().unwrap_or([1.0; 3]))
    }

    /// Multiplies the material color of instance `index` by a **linear** RGB tint. Returns
    /// `false` when `index` is out of range.
    pub fn set_color_at(&mut self, index: usize, linear_rgb: [f32; 3]) -> bool {
        if index >= self.matrices.len() {
            return false;
        }
        if self.color_at(index) == Some(linear_rgb) {
            return true;
        }
        if self.colors.is_empty() {
            self.colors = vec![[1.0; 3]; self.matrices.len()];
        }
        self.colors[index] = linear_rgb;
        self.version += 1;
        if let Some(bvh) = self.index.get_mut() {
            bvh.touch(index, self.version);
        }
        true
    }

    /// Counter that advances on every recorded change to the instances or the geometry.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Spatial index over the instances, built on first use and kept until enough instances
    /// have moved to warrant a new one.
    pub fn spatial_index(&self) -> &InstanceBvh {
        self.index.get_or_init(|| {
            let spare = self.spare.lock().ok().and_then(|mut spare| spare.take());
            InstanceBvh::build_reusing(spare, self.geometry_aabb, &self.matrices)
        })
    }

    /// Discards the spatial index so the next reader orders the instances afresh. A moved
    /// instance stays in the chunk it was built into, so chunks whose instances drift apart
    /// grow and overlap; the index is rebuilt on its own after as many writes as there are
    /// instances, and this does it sooner.
    pub fn rebuild_spatial_index(&mut self) {
        self.version += 1;
        self.drop_index();
    }

    /// Exact bounds of every instance in the node's local space, or `None` without instances.
    pub fn local_aabb(&self) -> Option<Aabb> {
        self.spatial_index().root_aabb()
    }

    /// Geometry a ray is tested against: the authored one when it has an exact ray test or is
    /// already a triangle mesh, otherwise its triangle mesh, built once.
    pub(crate) fn pick_geometry(&self) -> &Geometry {
        match &self.geometry {
            Geometry::Box(_)
            | Geometry::Sphere { .. }
            | Geometry::Plane(_)
            | Geometry::Custom(_) => &self.geometry,
            parametric => self.pick_geometry.get_or_init(|| {
                let data = parametric.to_mesh_data();
                let _ = data.local_aabb();
                data.warm_bvh();
                Geometry::Custom(Arc::new(data))
            }),
        }
    }

    fn drop_index(&mut self) {
        if let Some(old) = self.index.take()
            && let Ok(spare) = self.spare.get_mut()
        {
            *spare = Some(old);
        }
        self.writes_since_index = 0;
    }
}

/// Local-space bounds of one instance, collapsed to the origin when its matrix is not finite.
fn instance_aabb(geometry_aabb: Aabb, matrix: Mat4) -> Aabb {
    let aabb = transform_aabb(geometry_aabb, matrix);
    if aabb.min.is_finite() && aabb.max.is_finite() {
        aabb
    } else {
        ZERO_AABB
    }
}

fn union(a: Aabb, b: Aabb) -> Aabb {
    Aabb {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
    }
}

/// Spreads the low 10 bits of `v` so two zero bits follow each of them.
fn spread_bits(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    (x | (x << 2)) & 0x0924_9249
}

/// Stable 3-pass 10-bit LSD radix sort over `(morton_30bit << 32) | ascending_index` keys.
/// Preserves ascending index order on equal Morton codes (identical to `sort_unstable` when input
/// indices are `0..len`).
pub(crate) fn radix_sort_morton_keys(keys: &mut Vec<u64>, scratch: &mut Vec<u64>) {
    let n = keys.len();
    if n < 256 {
        keys.sort_unstable();
        return;
    }
    scratch.resize(n, 0);
    let mut counts = [[0_u32; 1024]; 3];
    for &k in keys.iter() {
        counts[0][((k >> 32) & 0x3ff) as usize] += 1;
        counts[1][((k >> 42) & 0x3ff) as usize] += 1;
        counts[2][((k >> 52) & 0x3ff) as usize] += 1;
    }
    for hist in &mut counts {
        let mut sum = 0_u32;
        for c in hist.iter_mut() {
            let v = *c;
            *c = sum;
            sum += v;
        }
    }
    for (pass, shift) in [32_u32, 42, 52].into_iter().enumerate() {
        let offsets = &mut counts[pass];
        let (src, dst) = if pass % 2 == 0 {
            (keys.as_slice(), scratch.as_mut_slice())
        } else {
            (scratch.as_slice(), keys.as_mut_slice())
        };
        for &k in src {
            let bucket = ((k >> shift) & 0x3ff) as usize;
            let pos = offsets[bucket] as usize;
            offsets[bucket] = (pos + 1) as u32;
            dst[pos] = k;
        }
    }
    // 3 passes end in `scratch`; swap buffers so `keys` owns the sorted result with zero copy.
    std::mem::swap(keys, scratch);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Outside,
    Inside,
    Straddling,
}

fn classify(frustum: &Frustum, aabb: &Aabb) -> Side {
    let center = (aabb.min + aabb.max) * 0.5;
    let half = (aabb.max - aabb.min) * 0.5;
    let mut side = Side::Inside;
    for plane in &frustum.planes {
        let reach = half.dot(plane.normal.abs());
        let distance = plane.normal.dot(center) + plane.d;
        if distance < -reach {
            return Side::Outside;
        }
        if distance < reach {
            side = Side::Straddling;
        }
    }
    side
}

/// Entry distance of the ray `origin + t * dir` into `aabb`, if it enters before `max_t`.
/// `inv_dir` is the per-axis reciprocal of `dir` from [`safe_reciprocal`].
fn ray_enters(origin: Vec3, inv_dir: Vec3, aabb: &Aabb, max_t: f32) -> Option<f32> {
    let t0 = (aabb.min - origin) * inv_dir;
    let t1 = (aabb.max - origin) * inv_dir;
    let enter = t0.min(t1).max_element().max(0.0);
    let exit = t0.max(t1).min_element();
    (enter <= exit && enter < max_t).then_some(enter)
}

/// Reciprocal of `dir` with axes the ray does not travel along given a huge finite value, so a
/// slab test never multiplies zero by infinity.
fn safe_reciprocal(dir: Vec3) -> Vec3 {
    let axis = |d: f32| {
        if d.abs() < 1e-30 {
            1e30_f32.copysign(d)
        } else {
            1.0 / d
        }
    };
    Vec3::new(axis(dir.x), axis(dir.y), axis(dir.z))
}

/// Deepest tree the traversal stacks hold: enough levels for `u32::MAX` instances.
const MAX_LEVELS: usize = 32;

/// Bounding-volume hierarchy over the instances of an [`InstancedMesh`], in the node's local
/// space.
///
/// Instances are ordered along a space-filling curve and cut into chunks of
/// [`InstanceBvh::CHUNK`] neighbours; the tree is built over the chunks. A position in that
/// order is a *slot*, which is also where a renderer keeps the instance in its buffer, so a
/// chunk or a subtree is always one contiguous range to upload or draw.
#[derive(Debug)]
pub struct InstanceBvh {
    id: u64,
    /// Scratch buffer for instance-ordered bounds during `build_reusing`.
    raw_bounds: Vec<Aabb>,
    /// Local bounds of each slot in contiguous Morton slot order (L1-friendly leaf tests).
    slot_bounds: Vec<Aabb>,
    /// Sort keys of the last build, kept for their allocation.
    keys: Vec<u64>,
    /// Ping-pong scratch buffer for `O(N)` 30-bit Morton radix sort.
    keys_scratch: Vec<u64>,
    order: Vec<u32>,
    slot_of: Vec<u32>,
    /// Bounds per level, leaves (chunks) first, the root last.
    boxes: Vec<Aabb>,
    /// Offset of each level in `boxes`.
    level_starts: Vec<u32>,
    chunk_versions: Vec<u64>,
}

impl InstanceBvh {
    /// Bytes the index occupies outside itself.
    fn heap_bytes(&self) -> usize {
        (self.raw_bounds.capacity() + self.slot_bounds.capacity() + self.boxes.capacity())
            * size_of::<Aabb>()
            + (self.keys.capacity() + self.keys_scratch.capacity() + self.chunk_versions.capacity())
                * size_of::<u64>()
            + (self.order.capacity() + self.slot_of.capacity() + self.level_starts.capacity())
                * size_of::<u32>()
    }

    /// Instances per leaf chunk.
    pub const CHUNK: usize = 32;

    /// Builds the index for instances of a geometry with local bounds `geometry_aabb` placed by
    /// `matrices`.
    pub fn build(geometry_aabb: Aabb, matrices: &[Mat4]) -> Self {
        Self::build_reusing(None, geometry_aabb, matrices)
    }

    /// [`Self::build`] in the allocations of `spare`, an index that is no longer used.
    fn build_reusing(spare: Option<Self>, geometry_aabb: Aabb, matrices: &[Mat4]) -> Self {
        Self::build_from_bounds(
            spare,
            matrices.iter().map(|&m| instance_aabb(geometry_aabb, m)),
        )
    }

    /// Builds an index from an exact-size iterator of per-instance local AABBs, reusing `spare`'s
    /// allocations when provided.
    pub(crate) fn build_from_bounds(
        spare: Option<Self>,
        bounds_iter: impl ExactSizeIterator<Item = Aabb>,
    ) -> Self {
        let count = bounds_iter.len();
        let mut bvh = spare.unwrap_or_else(|| Self {
            id: 0,
            raw_bounds: Vec::new(),
            slot_bounds: Vec::new(),
            keys: Vec::new(),
            keys_scratch: Vec::new(),
            order: Vec::new(),
            slot_of: Vec::new(),
            boxes: Vec::new(),
            level_starts: Vec::new(),
            chunk_versions: Vec::new(),
        });
        bvh.id = NEXT_INDEX_ID.fetch_add(1, Ordering::Relaxed);
        let Self {
            raw_bounds,
            slot_bounds,
            keys,
            keys_scratch,
            order,
            slot_of,
            boxes,
            level_starts,
            chunk_versions,
            ..
        } = &mut bvh;
        raw_bounds.clear();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        raw_bounds.reserve(count);
        for b in bounds_iter {
            let c = (b.min + b.max) * 0.5;
            lo = lo.min(c);
            hi = hi.max(c);
            raw_bounds.push(b);
        }
        // One scale for all three axes: a flat scatter then orders by the two axes it spreads
        // over, since its thin axis only reaches the low bits of the code.
        let inv_extent = 1023.0 / (hi - lo).max_element().max(1e-20);
        keys.clear();
        keys.extend(raw_bounds.iter().enumerate().map(|(i, b)| {
            let q =
                (((b.min + b.max) * 0.5 - lo) * inv_extent).clamp(Vec3::ZERO, Vec3::splat(1023.0));
            let code = spread_bits(q.x as u32)
                | (spread_bits(q.y as u32) << 1)
                | (spread_bits(q.z as u32) << 2);
            (u64::from(code) << 32) | i as u64
        }));
        radix_sort_morton_keys(keys, keys_scratch);
        order.clear();
        slot_bounds.clear();
        order.reserve(keys.len());
        slot_bounds.reserve(keys.len());
        slot_of.clear();
        slot_of.resize(count, 0);
        for (slot, &key) in keys.iter().enumerate() {
            let instance = key as u32;
            order.push(instance);
            slot_bounds.push(raw_bounds[instance as usize]);
            slot_of[instance as usize] = slot as u32;
        }

        boxes.clear();
        boxes.extend(
            slot_bounds
                .chunks(Self::CHUNK)
                .map(|chunk| chunk.iter().copied().reduce(union).unwrap_or(ZERO_AABB)),
        );
        let chunk_count = boxes.len();
        level_starts.clear();
        if chunk_count > 0 {
            level_starts.push(0_u32);
        }
        let mut level_len = chunk_count;
        while level_len > 1 {
            let start = boxes.len() - level_len;
            for pair in 0..level_len.div_ceil(2) {
                let left = boxes[start + pair * 2];
                let merged = match boxes.get(start + pair * 2 + 1) {
                    Some(right) if pair * 2 + 1 < level_len => union(left, *right),
                    _ => left,
                };
                boxes.push(merged);
            }
            level_starts.push((start + level_len) as u32);
            level_len = level_len.div_ceil(2);
        }
        chunk_versions.clear();
        chunk_versions.resize(chunk_count, 0);
        bvh
    }

    /// Identity of this build. A renderer that uploaded instances in this index's slot order
    /// can keep them for as long as the id is the same.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Instance held by each slot.
    #[inline]
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    /// Slot that holds instance `instance`.
    #[inline]
    pub fn slot_of(&self, instance: usize) -> Option<u32> {
        self.slot_of.get(instance).copied()
    }

    /// Number of leaf chunks.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunk_versions.len()
    }

    /// Slots of leaf chunk `chunk`.
    #[inline]
    pub fn chunk_slots(&self, chunk: usize) -> Range<u32> {
        self.node_slots(0, chunk)
    }

    /// [`InstancedMesh::version`] at the last write to an instance of `chunk` (`0` if never
    /// written since the index was built).
    #[inline]
    pub fn chunk_version(&self, chunk: usize) -> u64 {
        self.chunk_versions.get(chunk).copied().unwrap_or(0)
    }

    /// Bounds of every instance, or `None` without instances.
    #[inline]
    pub fn root_aabb(&self) -> Option<Aabb> {
        self.boxes.last().copied()
    }

    /// Bounds of leaf chunk `chunk`.
    #[inline]
    pub fn chunk_aabb(&self, chunk: usize) -> Option<Aabb> {
        (chunk < self.chunk_count()).then(|| self.boxes[chunk])
    }

    fn node_aabb(&self, level: usize, index: usize) -> Aabb {
        self.boxes[self.level_starts[level] as usize + index]
    }

    fn level_len(&self, level: usize) -> usize {
        let start = self.level_starts[level] as usize;
        let end = self
            .level_starts
            .get(level + 1)
            .map_or(self.boxes.len(), |s| *s as usize);
        end - start
    }

    fn node_slots(&self, level: usize, index: usize) -> Range<u32> {
        let total = self.order.len();
        let start = ((index << level) * Self::CHUNK).min(total);
        let end = (((index + 1) << level) * Self::CHUNK).min(total);
        start as u32..end as u32
    }

    /// Records `aabb` as the bounds of `instance`, refits its chunk and the nodes above it to
    /// the instances they hold, and stamps the chunk with `version`.
    fn refit(&mut self, instance: usize, aabb: Aabb, version: u64) {
        let Some(slot) = self.slot_of(instance) else {
            return;
        };
        let slot_idx = slot as usize;
        let prev = self.slot_bounds[slot_idx];
        self.slot_bounds[slot_idx] = aabb;
        let mut index = slot_idx / Self::CHUNK;
        self.chunk_versions[index] = version;
        let cur_chunk = self.boxes[index];
        // If `prev` did not touch any face of `cur_chunk`, moving it cannot shrink the chunk box,
        // so the exact tight box is `union(cur_chunk, aabb)` in O(1) without scanning all 32 slots.
        let strictly_inside = prev.min.x > cur_chunk.min.x
            && prev.min.y > cur_chunk.min.y
            && prev.min.z > cur_chunk.min.z
            && prev.max.x < cur_chunk.max.x
            && prev.max.y < cur_chunk.max.y
            && prev.max.z < cur_chunk.max.z;
        let mut tight = if strictly_inside {
            union(cur_chunk, aabb)
        } else {
            let slots = self.node_slots(0, index);
            self.slot_bounds[slots.start as usize..slots.end as usize]
                .iter()
                .copied()
                .reduce(union)
                .unwrap_or(ZERO_AABB)
        };
        for level in 0..self.level_starts.len() {
            let start = self.level_starts[level] as usize;
            if self.boxes[start + index] == tight {
                break;
            }
            self.boxes[start + index] = tight;
            let len = self.level_len(level);
            index /= 2;
            let left = self.boxes[start + index * 2];
            tight = match self.boxes.get(start + index * 2 + 1) {
                Some(right) if index * 2 + 1 < len => union(left, *right),
                _ => left,
            };
        }
    }

    /// Refits every leaf chunk and internal node AABB in place for `matrices` without changing
    /// [`Self::id`] or the instance slot ordering, stamping every chunk with `version`.
    ///
    /// Returns `true` if `matrices.len()` matches the index's instance count and the refit
    /// succeeded, or `false` if the count changed and a full [`Self::build`] is required.
    pub fn refit_all(&mut self, geometry_aabb: Aabb, matrices: &[Mat4], version: u64) -> bool {
        if matrices.len() != self.order.len() {
            return false;
        }
        for (slot, &instance) in self.order.iter().enumerate() {
            self.slot_bounds[slot] = instance_aabb(geometry_aabb, matrices[instance as usize]);
        }
        let chunk_count = self.chunk_versions.len();
        for (chunk, slice) in self
            .slot_bounds
            .chunks(Self::CHUNK)
            .enumerate()
            .take(chunk_count)
        {
            self.boxes[chunk] = slice.iter().copied().reduce(union).unwrap_or(ZERO_AABB);
            self.chunk_versions[chunk] = version;
        }
        for level in 1..self.level_starts.len() {
            let child_start = self.level_starts[level - 1] as usize;
            let child_len = self.level_len(level - 1);
            let dst_start = self.level_starts[level] as usize;
            let dst_len = self.level_len(level);
            for pair in 0..dst_len {
                let left = self.boxes[child_start + pair * 2];
                let merged = if pair * 2 + 1 < child_len {
                    union(left, self.boxes[child_start + pair * 2 + 1])
                } else {
                    left
                };
                self.boxes[dst_start + pair] = merged;
            }
        }
        true
    }

    /// Stamps the chunk of `instance` with `version` without touching its bounds.
    fn touch(&mut self, instance: usize, version: u64) {
        if let Some(slot) = self.slot_of(instance) {
            self.chunk_versions[slot as usize / Self::CHUNK] = version;
        }
    }

    /// Appends to `out` the slot ranges whose chunks `frustum` may see, in ascending order with
    /// neighbouring ranges merged (the first into the last range already in `out`, when they
    /// touch). `world` carries the index's local space into the space of
    /// `frustum`. A chunk is kept or skipped whole.
    pub fn visible_slots(&self, frustum: &Frustum, world: Mat4, out: &mut Vec<Range<u32>>) {
        let Some(top) = self.level_starts.len().checked_sub(1) else {
            return;
        };
        let mut emit = |range: Range<u32>| match out.last_mut() {
            Some(last) if last.end == range.start => last.end = range.end,
            _ => out.push(range),
        };
        let mut stack = [(0_usize, 0_usize); MAX_LEVELS * 2];
        let mut depth = 1;
        stack[0] = (top, 0);
        while depth > 0 {
            depth -= 1;
            let (level, index) = stack[depth];
            let aabb = transform_aabb(self.node_aabb(level, index), world);
            match classify(frustum, &aabb) {
                Side::Outside => {}
                Side::Inside => emit(self.node_slots(level, index)),
                Side::Straddling if level == 0 => emit(self.node_slots(level, index)),
                Side::Straddling => {
                    let below = self.level_len(level - 1);
                    // Right child first so the left one is visited first.
                    if index * 2 + 1 < below {
                        stack[depth] = (level - 1, index * 2 + 1);
                        depth += 1;
                    }
                    stack[depth] = (level - 1, index * 2);
                    depth += 1;
                }
            }
        }
    }

    /// Finds the nearest instance along the ray `origin + t * dir` (in the index's local space)
    /// closer than `max_t`.
    ///
    /// `hit(instance, nearest_so_far)` tests one instance exactly and returns its distance.
    /// Chunks are visited front to back and skipped once they start beyond the nearest hit, so
    /// a ray tests the instances of a few chunks, not all of them. Returns the instance and its
    /// distance.
    pub fn raycast(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        mut hit: impl FnMut(u32, f32) -> Option<f32>,
    ) -> Option<(u32, f32)> {
        let top = self.level_starts.len().checked_sub(1)?;
        let inv_dir = safe_reciprocal(dir);
        let mut nearest = max_t;
        let mut found = None;
        let mut stack = [(0_usize, 0_usize, 0.0_f32); MAX_LEVELS * 2];
        let mut depth = 1;
        stack[0] = (
            top,
            0,
            ray_enters(origin, inv_dir, &self.node_aabb(top, 0), nearest)?,
        );
        while depth > 0 {
            depth -= 1;
            let (level, index, enter) = stack[depth];
            if enter >= nearest {
                continue;
            }
            if level == 0 {
                let slots = self.node_slots(0, index);
                for slot in slots.start as usize..slots.end as usize {
                    if ray_enters(origin, inv_dir, &self.slot_bounds[slot], nearest).is_none() {
                        continue;
                    }
                    let instance = self.order[slot];
                    if let Some(t) = hit(instance, nearest)
                        && t < nearest
                    {
                        nearest = t;
                        found = Some((instance, t));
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
            // Push the farther child first so the nearer one is popped first.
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
        found
    }
}

mod draw;
mod lod;
pub use draw::InstanceDraw;

#[cfg(test)]
mod tests;
