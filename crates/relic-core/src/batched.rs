//! [`BatchedMesh`]: instances of several geometries that share one material, held by a single
//! scene node (the `THREE.BatchedMesh` analogue).
//!
//! Where an [`InstancedMesh`] repeats one geometry, a batch holds a list of geometries and each
//! instance names the one it draws. A forest of mixed trees and rocks, or a set of fasteners in
//! a handful of sizes, is then one node, with one material, picked per instance and culled a
//! chunk of instances at a time.

use std::sync::OnceLock;

use glam::Mat4;

use crate::cull::transform_aabb;
use crate::geometry::Geometry;
use crate::instanced::{InstanceBvh, InstanceDraw, InstancedMesh};
use crate::material::StandardMaterial;
use crate::raycast::Aabb;
use crate::scene::Transform;

/// The instances that draw one geometry of a [`BatchedMesh`].
#[derive(Clone, Debug)]
struct Part {
    instances: InstancedMesh,
    /// Batch-wide id of each instance of `instances`, in its order.
    ids: Vec<u32>,
}

/// Where a batch-wide instance id is stored: a geometry, and an index among its instances.
#[derive(Clone, Copy, Debug)]
struct Slot {
    geometry: u32,
    local: u32,
}

/// Read-only view of the instances that draw one geometry of a [`BatchedMesh`], from
/// [`BatchedMesh::part`]. Its instance `i` is instance [`Self::instance_ids`]`[i]` of the batch.
#[derive(Clone, Copy, Debug)]
pub struct BatchPart<'a> {
    part: &'a Part,
}

impl<'a> BatchPart<'a> {
    /// Geometry these instances draw.
    #[inline]
    pub fn geometry(&self) -> &'a Geometry {
        self.part.instances.geometry()
    }

    /// Number of instances that draw the geometry.
    #[inline]
    pub fn instance_count(&self) -> usize {
        self.part.ids.len()
    }

    /// Batch-wide id of each instance, in the order of [`Self::matrices`].
    #[inline]
    pub fn instance_ids(&self) -> &'a [u32] {
        &self.part.ids
    }

    /// Local matrix of each instance.
    #[inline]
    pub fn matrices(&self) -> &'a [Mat4] {
        self.part.instances.matrices()
    }

    /// **Linear** RGB tint of each instance, or `None` while none of them has been tinted.
    #[inline]
    pub fn colors(&self) -> Option<&'a [[f32; 3]]> {
        self.part.instances.colors()
    }

    /// Counter that advances on every recorded change to these instances.
    #[inline]
    pub fn version(&self) -> u64 {
        self.part.instances.version()
    }

    /// Spatial index over these instances, numbered as in [`Self::matrices`].
    #[inline]
    pub fn spatial_index(&self) -> &'a InstanceBvh {
        self.part.instances.spatial_index()
    }

    /// The instances as the mesh that stores them.
    #[inline]
    pub(crate) fn instances(&self) -> &'a InstancedMesh {
        &self.part.instances
    }
}

/// Instances of several [`Geometry`]s sharing one [`StandardMaterial`], attached to a single
/// scene node.
///
/// Register geometries with [`Self::add_geometry`], then add instances of them with
/// [`Self::add_instance`]. Geometries and instances are named by the ids those calls return;
/// ids count up from zero and stay put when other instances move or change geometry. Instance
/// matrices are local to the node. Add a batch to a scene with
/// [`crate::Scene::add_batched_mesh`] or [`crate::Scene::upsert_batched_mesh`].
///
/// A pick reports the instance in [`crate::RayHit::instance_id`]; [`Self::geometry_id_at`]
/// names the geometry that instance draws.
///
/// Each geometry is drawn like an [`InstancedMesh`] and has its limits: shear is dropped, a
/// translucent batch is sorted against the rest of the scene as one object per geometry, and
/// [`StandardMaterial::wireframe`] is not drawn.
///
/// A batch suits a few geometries with many instances each. Every geometry keeps its own
/// vertex buffer, instance buffer and spatial index and costs at least one draw, so a batch
/// of many geometries with a handful of instances each draws, culls and picks no faster than
/// separate meshes would.
///
/// Instances are removed from the end, with [`Self::set_instance_count`]. To take one out of
/// the middle, give it a zero scale.
#[derive(Debug)]
pub struct BatchedMesh {
    /// Label of the scene node this batch is attached to.
    pub name: String,
    /// Surface material shared by every instance of every geometry.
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
    parts: Vec<Part>,
    slots: Vec<Slot>,
    /// Lazy unified spatial index across all parts for O(log N) single-BVH picking when the batch
    /// holds multiple geometries.
    pick_index: OnceLock<InstanceBvh>,
}

impl Clone for BatchedMesh {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            material: self.material,
            pickable: self.pickable,
            cast_shadow: self.cast_shadow,
            receive_shadow: self.receive_shadow,
            frustum_culled: self.frustum_culled,
            reflect_in_mirrors: self.reflect_in_mirrors,
            parts: self.parts.clone(),
            slots: self.slots.clone(),
            pick_index: OnceLock::new(),
        }
    }
}

impl BatchedMesh {
    /// Creates a batch with no geometries and no instances.
    pub fn new(material: impl Into<StandardMaterial>) -> Self {
        Self {
            name: String::from("BatchedMesh"),
            material: material.into(),
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
            parts: Vec::new(),
            slots: Vec::new(),
            pick_index: OnceLock::new(),
        }
    }

    /// Creates a batch of `geometries`, whose ids are their positions in the list.
    pub fn from_geometries(
        geometries: impl IntoIterator<Item = impl Into<Geometry>>,
        material: impl Into<StandardMaterial>,
    ) -> Self {
        let mut batch = Self::new(material);
        batch.set_geometries(geometries);
        batch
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

    /// Registers `geometry` and returns its id.
    pub fn add_geometry(&mut self, geometry: impl Into<Geometry>) -> u32 {
        let id = self.parts.len() as u32;
        self.parts.push(Part {
            instances: InstancedMesh::new(geometry, self.material, 0),
            ids: Vec::new(),
        });
        id
    }

    /// Makes `geometries` the geometries of the batch, their ids being their positions in the
    /// list. Stating the list the batch already has changes nothing.
    ///
    /// A geometry replaces the one that had its id, whose instances then draw the new one.
    /// When the list is shorter than before, instances of the geometries it no longer has draw
    /// geometry `0`; an empty list removes every instance.
    pub fn set_geometries(&mut self, geometries: impl IntoIterator<Item = impl Into<Geometry>>) {
        self.invalidate_pick_index();
        let mut kept = 0;
        for geometry in geometries {
            match self.parts.get_mut(kept) {
                Some(part) => part.instances.set_geometry(geometry),
                None => {
                    self.add_geometry(geometry);
                }
            }
            kept += 1;
        }
        if kept == 0 {
            self.parts.clear();
            self.slots.clear();
            return;
        }
        if kept < self.parts.len() {
            for instance in 0..self.slots.len() {
                if self.slots[instance].geometry as usize >= kept {
                    self.set_geometry_id_at(instance, 0);
                }
            }
            self.parts.truncate(kept);
        }
    }

    /// The settings a renderer compares between frames, one per registered geometry: its
    /// instances' geometry and version with this mesh's material and flags.
    ///
    /// Every field is classified here, so adding one fails to compile until it is.
    #[doc(hidden)]
    pub fn draw_settings(&self) -> impl Iterator<Item = InstanceDraw<'_>> {
        let Self {
            name: _,
            material,
            pickable,
            cast_shadow,
            receive_shadow,
            frustum_culled,
            reflect_in_mirrors,
            parts,
            // Where each instance lives; moving one edits its parts' matrices.
            slots: _,
            pick_index: _,
        } = self;
        let flags = [
            *pickable,
            *cast_shadow,
            *receive_shadow,
            *frustum_culled,
            *reflect_in_mirrors,
        ];
        parts.iter().map(move |Part { instances, ids: _ }| {
            let part = instances.draw_settings();
            InstanceDraw {
                geometry: part.geometry,
                material: *material,
                flags,
                render_order: part.render_order,
                version: part.version,
            }
        })
    }

    /// Number of registered geometries.
    #[inline]
    pub fn geometry_count(&self) -> usize {
        self.parts.len()
    }

    /// Geometry registered under `geometry_id`.
    #[inline]
    pub fn geometry(&self, geometry_id: u32) -> Option<&Geometry> {
        self.part(geometry_id).map(|part| part.geometry())
    }

    /// The instances that draw `geometry_id`: their matrices, tints and spatial index.
    #[inline]
    pub fn part(&self, geometry_id: u32) -> Option<BatchPart<'_>> {
        let part = self.parts.get(geometry_id as usize)?;
        Some(BatchPart { part })
    }

    /// Ids of the instances that draw `geometry_id`, in the order [`Self::part`] holds them.
    #[inline]
    pub fn instance_ids(&self, geometry_id: u32) -> &[u32] {
        self.parts
            .get(geometry_id as usize)
            .map_or(&[], |p| p.ids.as_slice())
    }

    /// Number of instances across all geometries.
    #[inline]
    pub fn instance_count(&self) -> usize {
        self.slots.len()
    }

    /// Adds an instance of `geometry_id` at the local `matrix` and returns its id, or `None`
    /// when no such geometry is registered.
    pub fn add_instance(&mut self, geometry_id: u32, matrix: Mat4) -> Option<u32> {
        if geometry_id as usize >= self.parts.len() {
            return None;
        }
        let instance = self.slots.len() as u32;
        self.slots.push(Slot {
            geometry: geometry_id,
            local: 0,
        });
        self.attach(instance, geometry_id, matrix, [1.0; 3]);
        Some(instance)
    }

    /// Grows or shrinks to `count` instances. Existing instances keep their geometry, matrix
    /// and tint; new ones draw geometry `0` at the node's origin, untinted. A batch without
    /// geometries stays empty.
    pub fn set_instance_count(&mut self, count: usize) {
        while self.slots.len() > count {
            self.detach(self.slots.len() - 1);
            self.slots.pop();
        }
        while self.slots.len() < count && self.add_instance(0, Mat4::IDENTITY).is_some() {}
    }

    /// Id of the geometry instance `index` draws.
    #[inline]
    pub fn geometry_id_at(&self, index: usize) -> Option<u32> {
        self.slots.get(index).map(|slot| slot.geometry)
    }

    /// Makes instance `index` draw `geometry_id`, keeping its matrix and tint. Returns `false`
    /// when either is out of range.
    ///
    /// Stating the geometry an instance already draws changes nothing. A real change rebuilds
    /// the spatial index of both geometries involved and uploads all their instances again, so
    /// it costs time in proportion to the instances of those two geometries: cheap for an
    /// edit, not for switching many instances every frame.
    pub fn set_geometry_id_at(&mut self, index: usize, geometry_id: u32) -> bool {
        if geometry_id as usize >= self.parts.len() {
            return false;
        }
        match self.slots.get(index) {
            None => return false,
            Some(slot) if slot.geometry == geometry_id => return true,
            Some(_) => {}
        }
        let Some((matrix, color)) = self.detach(index) else {
            return false;
        };
        self.attach(index as u32, geometry_id, matrix, color);
        true
    }

    /// Local matrix of instance `index`.
    pub fn matrix_at(&self, index: usize) -> Option<Mat4> {
        let (part, local) = self.locate(index)?;
        part.instances.matrix_at(local)
    }

    /// Sets the local matrix of instance `index`. Returns `false` when `index` is out of range.
    /// Writing the matrix an instance already has records no change.
    pub fn set_matrix_at(&mut self, index: usize, matrix: Mat4) -> bool {
        let changed = self
            .locate_mut(index)
            .is_some_and(|(part, local)| part.instances.set_matrix_at(local, matrix));
        if changed {
            self.invalidate_pick_index();
        }
        changed
    }

    /// Sets the local [`Transform`] of instance `index` (see [`Self::set_matrix_at`]).
    #[inline]
    pub fn set_transform_at(&mut self, index: usize, transform: Transform) -> bool {
        self.set_matrix_at(index, transform.local_matrix())
    }

    /// States the geometry and local matrix of instance `index` in one call: the way to
    /// re-describe a batch every frame, since an unchanged instance records no change.
    pub fn set_instance_at(&mut self, index: usize, geometry_id: u32, matrix: Mat4) -> bool {
        self.set_geometry_id_at(index, geometry_id) && self.set_matrix_at(index, matrix)
    }

    /// **Linear** RGB tint of instance `index` (white when untinted).
    pub fn color_at(&self, index: usize) -> Option<[f32; 3]> {
        let (part, local) = self.locate(index)?;
        part.instances.color_at(local)
    }

    /// Multiplies the material color of instance `index` by a **linear** RGB tint. Returns
    /// `false` when `index` is out of range.
    pub fn set_color_at(&mut self, index: usize, linear_rgb: [f32; 3]) -> bool {
        self.locate_mut(index)
            .is_some_and(|(part, local)| part.instances.set_color_at(local, linear_rgb))
    }

    /// Discards the spatial index of every geometry so the next reader builds tight ones (see
    /// [`InstancedMesh::rebuild_spatial_index`]).
    pub fn rebuild_spatial_index(&mut self) {
        self.invalidate_pick_index();
        for part in &mut self.parts {
            part.instances.rebuild_spatial_index();
        }
    }

    #[inline]
    fn invalidate_pick_index(&mut self) {
        if self.pick_index.get().is_some() {
            self.pick_index = OnceLock::new();
        }
    }

    /// Unified spatial index across every geometry part, indexed by batch-wide instance id.
    pub(crate) fn pick_spatial_index(&self) -> &InstanceBvh {
        self.pick_index.get_or_init(|| {
            let part_aabbs: Vec<Aabb> = self
                .parts
                .iter()
                .map(|p| {
                    p.instances.geometry().local_aabb().unwrap_or(Aabb {
                        min: glam::Vec3::ZERO,
                        max: glam::Vec3::ZERO,
                    })
                })
                .collect();
            InstanceBvh::build_from_bounds(
                None,
                self.slots.iter().map(|slot| {
                    let g = slot.geometry as usize;
                    let part = &self.parts[g];
                    let m = part.instances.matrices()[slot.local as usize];
                    transform_aabb(part_aabbs[g], m)
                }),
            )
        })
    }

    /// Returns `(geometry_id, local_index)` for a batch-wide instance id.
    #[inline]
    pub(crate) fn locate_instance(&self, instance_id: u32) -> Option<(u32, usize)> {
        let slot = self.slots.get(instance_id as usize)?;
        Some((slot.geometry, slot.local as usize))
    }

    /// Bounds of every instance in the node's local space, or `None` without instances.
    pub fn local_aabb(&self) -> Option<Aabb> {
        self.parts
            .iter()
            .filter_map(|part| part.instances.local_aabb())
            .reduce(|a, b| Aabb {
                min: a.min.min(b.min),
                max: a.max.max(b.max),
            })
    }

    fn locate(&self, index: usize) -> Option<(&Part, usize)> {
        let slot = self.slots.get(index)?;
        Some((self.parts.get(slot.geometry as usize)?, slot.local as usize))
    }

    fn locate_mut(&mut self, index: usize) -> Option<(&mut Part, usize)> {
        let slot = self.slots.get(index)?;
        Some((
            self.parts.get_mut(slot.geometry as usize)?,
            slot.local as usize,
        ))
    }

    /// Takes `instance` out of the geometry that holds it and returns its matrix and tint. The
    /// last instance of that geometry fills the gap. The slot of `instance` is left stale: the
    /// caller re-attaches or removes it.
    fn detach(&mut self, instance: usize) -> Option<(Mat4, [f32; 3])> {
        self.invalidate_pick_index();
        let Slot { geometry, local } = *self.slots.get(instance)?;
        let part = self.parts.get_mut(geometry as usize)?;
        let local = local as usize;
        let last = part.ids.len().checked_sub(1)?;
        let removed = (
            part.instances.matrix_at(local)?,
            part.instances.color_at(local)?,
        );
        if local != last {
            let moved = part.ids[last];
            if let (Some(matrix), Some(color)) = (
                part.instances.matrix_at(last),
                part.instances.color_at(last),
            ) {
                part.instances.set_matrix_at(local, matrix);
                part.instances.set_color_at(local, color);
            }
            part.ids[local] = moved;
            self.slots[moved as usize].local = local as u32;
        }
        part.ids.pop();
        part.instances.set_instance_count(last);
        Some(removed)
    }

    /// Appends `instance` to the instances of `geometry` and points its slot there.
    fn attach(&mut self, instance: u32, geometry: u32, matrix: Mat4, color: [f32; 3]) {
        self.invalidate_pick_index();
        let Some(part) = self.parts.get_mut(geometry as usize) else {
            return;
        };
        let local = part.ids.len();
        part.ids.push(instance);
        part.instances.set_instance_count(local + 1);
        part.instances.set_matrix_at(local, matrix);
        part.instances.set_color_at(local, color);
        self.slots[instance as usize] = Slot {
            geometry,
            local: local as u32,
        };
    }
}

#[cfg(test)]
mod tests;
