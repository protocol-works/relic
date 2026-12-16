//! Drawing of [`relic_core::InstancedMesh`] and [`relic_core::BatchedMesh`] nodes.
//!
//! An instanced node owns one batch, a batched node one per geometry. A batch's instance buffer
//! is retained on the GPU in the slot order of the [`relic_core::InstanceBvh`] of its
//! instances. A frame uploads only the chunks written since the last one, then walks the
//! hierarchy against the camera and each shadow frustum to draw the slot ranges in view.
//!
//! The node's world matrix and its material are baked into every instance, so a frame in which
//! either changed, like one after the index was rebuilt, writes every instance of the batch
//! again ([`plan_sync`]). An index is rebuilt after enough instances moved, after the count
//! changed, and (for a batched node) after an instance joined or left the geometry. Any other
//! frame visits chunks, not instances.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use relic_core::{
    Aabb, BatchPart, Camera, Frustum, Geometry, InstanceBvh, InstancedMesh, NodeId, Scene,
    StandardMaterial, transform_aabb,
};

use super::{
    Bounds, GeoBatch, GeoKey, MatTexKey, MeshDraw, Renderer, ShadowBatchDraw, SortedItem,
    SortedKind, TransmissiveItem, TransmissiveKind, base_mesh, base_scale, draw::is_node_outlined,
    mesh_pipeline_key,
};
use crate::mesh::instance_ext::volume_scale;
use crate::mesh::{InstanceData, InstancedMeshPass};
use crate::shadow::MAX_SHADOW_MAPS;

/// What a retained instance buffer was last written from.
#[derive(Debug)]
struct InstancedState {
    index_id: u64,
    version: u64,
    geometry: GeoKey,
    world: Mat4,
    material: StandardMaterial,
    receive_shadow: bool,
    /// World-space bounds of the instances: the union of the chunk bounds, which stays tight
    /// under a rotated node where the bounds of the whole mesh would not.
    world_aabb: Option<Aabb>,
}

/// Upload state of every retained batch, with scratch buffers reused across batches and frames.
#[derive(Debug, Default)]
pub(super) struct InstancedCache {
    states: HashMap<GeoKey, InstancedState>,
    scratch: Vec<InstanceData>,
    ranges: Vec<Range<u32>>,
    /// Shadow casters of the frame being prepared.
    casters: Vec<InstancedCaster>,
}

/// What a frame writes to a retained instance buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sync {
    /// The buffer already holds this frame's instances.
    Nothing,
    /// Only the chunks stamped after the version the buffer was written from.
    StaleChunks,
    /// Every instance.
    Everything,
}

/// Decides what to write from the state the buffer was `previous`ly written from, the
/// `current` one, and whether the buffer was `reallocated` (which loses its contents).
///
/// The buffer is laid out in the slot order of one spatial index and holds instances composed
/// with the node's world matrix, material and shadow flag, so a change to any of those leaves
/// no slot valid.
fn plan_sync(
    previous: Option<&InstancedState>,
    current: &InstancedState,
    reallocated: bool,
) -> Sync {
    match previous {
        Some(p)
            if !reallocated
                && p.index_id == current.index_id
                && p.geometry == current.geometry
                && p.world == current.world
                && p.material == current.material
                && p.receive_shadow == current.receive_shadow =>
        {
            if p.version == current.version {
                Sync::Nothing
            } else {
                Sync::StaleChunks
            }
        }
        _ => Sync::Everything,
    }
}

/// What one retained batch is written from: a geometry and the instances that draw it.
#[derive(Clone, Copy)]
struct Instances<'a> {
    geometry: &'a Geometry,
    matrices: &'a [Mat4],
    colors: Option<&'a [[f32; 3]]>,
    version: u64,
    index: &'a InstanceBvh,
}

impl Instances<'_> {
    fn count(&self) -> usize {
        self.matrices.len()
    }
}

impl<'a> From<&'a InstancedMesh> for Instances<'a> {
    fn from(mesh: &'a InstancedMesh) -> Self {
        Self {
            geometry: mesh.geometry(),
            matrices: mesh.matrices(),
            colors: mesh.colors(),
            version: mesh.version(),
            index: mesh.spatial_index(),
        }
    }
}

impl<'a> From<BatchPart<'a>> for Instances<'a> {
    fn from(part: BatchPart<'a>) -> Self {
        Self {
            geometry: part.geometry(),
            matrices: part.matrices(),
            colors: part.colors(),
            version: part.version(),
            index: part.spatial_index(),
        }
    }
}

/// Instances retained in one batch: an [`InstancedMesh`], or the instances of one geometry of
/// a [`relic_core::BatchedMesh`] under the material and flags of the batch.
struct Part<'a> {
    key: GeoKey,
    node: NodeId,
    instances: Instances<'a>,
    material: &'a StandardMaterial,
    cast_shadow: bool,
    receive_shadow: bool,
    frustum_culled: bool,
    reflect_in_mirrors: bool,
}

/// The parts of every instanced and batched node of `scene`.
fn parts(scene: &Scene) -> impl Iterator<Item = Part<'_>> {
    let instanced = scene.instanced_meshes().iter().map(|entry| Part {
        key: GeoKey::Instanced(entry.node),
        node: entry.node,
        instances: Instances::from(&entry.mesh),
        material: &entry.mesh.material,
        cast_shadow: entry.mesh.cast_shadow,
        receive_shadow: entry.mesh.receive_shadow,
        frustum_culled: entry.mesh.frustum_culled,
        reflect_in_mirrors: entry.mesh.reflect_in_mirrors,
    });
    let batched = scene.batched_meshes().iter().flat_map(|entry| {
        let batch = &entry.mesh;
        (0..batch.geometry_count() as u32).filter_map(move |geometry| {
            Some(Part {
                key: GeoKey::Batched(entry.node, geometry),
                node: entry.node,
                instances: batch.part(geometry)?.into(),
                material: &batch.material,
                cast_shadow: batch.cast_shadow,
                receive_shadow: batch.receive_shadow,
                frustum_culled: batch.frustum_culled,
                reflect_in_mirrors: batch.reflect_in_mirrors,
            })
        })
    });
    instanced.chain(batched)
}

/// The instances behind a retained batch key, and whether they are culled.
fn instances_of(scene: &Scene, key: GeoKey) -> Option<(Instances<'_>, bool)> {
    match key {
        GeoKey::Instanced(node) => {
            let mesh = scene.instanced_mesh(node)?;
            Some((mesh.into(), mesh.frustum_culled))
        }
        GeoKey::Batched(node, geometry) => {
            let batch = scene.batched_mesh(node)?;
            Some((batch.part(geometry)?.into(), batch.frustum_culled))
        }
        _ => None,
    }
}

/// An opaque retained batch that casts shadows this frame.
#[derive(Debug)]
pub(super) struct InstancedCaster {
    node: NodeId,
    key: GeoKey,
    cutout: Option<(MatTexKey, bool)>,
}

/// Turns local instance matrices into the GPU instances of one mesh.
struct Composer<'a> {
    template: InstanceData,
    material: &'a StandardMaterial,
    world: Mat4,
    geom_scale: Vec3,
    matrices: &'a [Mat4],
    colors: Option<&'a [[f32; 3]]>,
}

impl Composer<'_> {
    fn instance(&self, index: u32) -> InstanceData {
        let i = index as usize;
        let local = self.matrices.get(i).copied().unwrap_or(Mat4::IDENTITY);
        let (scale, rotation, position) = (self.world * local).to_scale_rotation_translation();
        // A collapsed instance (zero scale is the usual way to hide one) has no rotation.
        let rotation = if rotation.is_finite() {
            rotation
        } else {
            Quat::IDENTITY
        };
        let scale = if scale.is_finite() { scale } else { Vec3::ZERO };
        let tint = self
            .colors
            .and_then(|c| c.get(i))
            .copied()
            .unwrap_or([1.0; 3]);
        let mut instance = self.template;
        instance.pos_emissive[..3].copy_from_slice(&position.to_array());
        instance.scale_fog[..3].copy_from_slice(&(scale * self.geom_scale).to_array());
        instance.rotation = rotation.to_array();
        for (channel, out) in instance.color_metallic[..3].iter_mut().enumerate() {
            *out = self.material.color[channel] * tint[channel];
        }
        instance.set_volume_thickness(self.material.thickness * volume_scale(scale));
        instance
    }

    /// Fills `out` with the instances of `slots`, in slot order.
    fn fill(&self, index: &InstanceBvh, slots: Range<u32>, out: &mut Vec<InstanceData>) {
        out.clear();
        out.extend(
            index.order()[slots.start as usize..slots.end as usize]
                .iter()
                .map(|instance| self.instance(*instance)),
        );
    }
}

impl Renderer {
    /// Brings the retained instance buffer of every visible [`relic_core::InstancedMesh`] and
    /// [`relic_core::BatchedMesh`] geometry up to date and queues the slot ranges `camera`
    /// sees: opaque ones straight into the opaque phase, translucent and refractive ones into
    /// `sorted` and `transmissive`.
    ///
    /// Batches that cast shadows are kept for [`Self::assign_instanced_shadow_draws`], their
    /// bounds added to `caster_bounds`, or to `plane_bounds` for a plane, like any other mesh.
    pub(super) fn collect_instanced(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, camera): (&Scene, &Camera),
        (caster_bounds, plane_bounds): (&mut Bounds, &mut Bounds),
        (sorted, transmissive): (&mut Vec<SortedItem>, &mut Vec<TransmissiveItem>),
    ) {
        let batches = &self.batches;
        self.instanced
            .states
            .retain(|key, _| batches.contains_key(key));
        let mut casters = std::mem::take(&mut self.instanced.casters);
        casters.clear();
        let frame = self.frame;
        let frustum = Frustum::from_camera(camera);
        let forward = camera.forward();
        let worlds = scene.graph().world_matrices_slice();
        let mut ranges = std::mem::take(&mut self.instanced.ranges);

        let mirror_pass = self.offscreen.is_mirror_pass();
        for part in parts(scene) {
            if mirror_pass && !part.reflect_in_mirrors {
                continue;
            }
            let mesh = part.instances;
            let count = mesh.count();
            let (key, material) = (part.key, part.material);
            if count == 0 || material.wireframe || !scene.graph().world_visible(part.node) {
                continue;
            }
            let world = worlds
                .get(part.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world_aabb = self.sync_instanced(device, queue, &part, world, frame);

            let index = mesh.index;
            let tex = self.resolve_material_textures(device, queue, scene, material, frame);
            let pipeline = mesh_pipeline_key(material);

            ranges.clear();
            if part.frustum_culled {
                index.visible_slots(&frustum, world, &mut ranges);
            } else {
                ranges.push(0..count as u32);
            }
            let visible: u32 = ranges.iter().map(|r| r.len() as u32).sum();
            self.stats.instances += visible;
            self.stats.culled_meshes += count as u32 - visible;

            let opaque = !material.is_transparent() && !material.is_transmissive();
            if opaque && part.cast_shadow {
                match world_aabb {
                    Some(aabb) if matches!(mesh.geometry, Geometry::Plane(_)) => {
                        plane_bounds.add_aabb(aabb);
                    }
                    Some(aabb) => caster_bounds.add_aabb(aabb),
                    None => {}
                }
                casters.push(InstancedCaster {
                    node: part.node,
                    key,
                    cutout: material
                        .is_alpha_masked()
                        .then_some((tex, material.double_sided)),
                });
            }

            let outlined = is_node_outlined(scene, part.node);
            let center = world_aabb.map_or_else(|| world.w_axis.truncate(), |b| b.center());
            let depth = (center - camera.eye).dot(forward);
            for range in &ranges {
                if outlined {
                    self.outline_mesh_draws.push((key, range.clone()));
                }
                let draw = MeshDraw {
                    key,
                    range: range.clone(),
                    pipeline,
                    tex,
                };
                if material.is_transmissive() {
                    transmissive.push(TransmissiveItem {
                        depth,
                        order: transmissive.len(),
                        kind: TransmissiveKind::Batch(draw),
                    });
                } else if material.is_transparent() {
                    sorted.push(SortedItem {
                        depth,
                        order: sorted.len(),
                        kind: SortedKind::Batch(draw),
                    });
                } else {
                    Self::push_mesh_draw(&mut self.opaque_draws, draw);
                }
            }
        }
        self.instanced.ranges = ranges;
        self.instanced.casters = casters;
    }

    /// Uploads what changed in `part` since its instance buffer was last written: nothing,
    /// the chunks holding rewritten instances, or (after a new spatial index, material, node
    /// transform or buffer) every instance. Returns the world-space bounds of the instances.
    fn sync_instanced(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        part: &Part<'_>,
        world: Mat4,
        frame: u64,
    ) -> Option<Aabb> {
        let mesh = part.instances;
        let geometry = mesh.geometry;
        let geo = GeoKey::of(geometry);
        let key = part.key;
        let index = mesh.index;
        let count = mesh.count();
        let previous = self.instanced.states.get(&key);
        if previous.is_some_and(|s| s.geometry != geo) {
            self.batches.remove(&key);
        }

        let mesh_shared = &self.mesh_shared;
        let batch = self.batches.entry(key).or_insert_with(|| {
            let base = base_mesh(geometry);
            GeoBatch {
                pass: InstancedMeshPass::with_shared(device, Arc::clone(mesh_shared), &base, count),
                mesh: base,
                instances: Vec::new(),
                bevel: geo == GeoKey::Box,
                order: usize::MAX,
                uses_shared_scene_bg: false,
                last_used: frame,
            }
        });
        batch.last_used = frame;
        if batch.order == usize::MAX {
            batch.order = self.batch_order.len();
            self.batch_order.push(key);
        }
        let reallocated = batch.pass.retain_instances(device, count);

        let current = InstancedState {
            index_id: index.id(),
            version: mesh.version,
            geometry: geo,
            world,
            material: *part.material,
            receive_shadow: part.receive_shadow,
            world_aabb: None,
        };
        let plan = plan_sync(previous, &current, reallocated);
        let written_from = previous.map_or(0, |state| state.version);
        if plan == Sync::Nothing {
            return previous.and_then(|state| state.world_aabb);
        }
        if previous.is_some() {
            // Moved, edited or restyled instances, which carry no motion vectors.
            self.motion.note_change();
        }

        let composer = Composer {
            template: InstanceData::for_material(
                part.material,
                part.receive_shadow,
                Vec3::ZERO,
                (Vec3::ONE, Vec3::ONE),
                Quat::IDENTITY,
            ),
            material: part.material,
            world,
            geom_scale: base_scale(geometry),
            matrices: mesh.matrices,
            colors: mesh.colors,
        };
        let scratch = &mut self.instanced.scratch;
        match plan {
            Sync::Everything => {
                composer.fill(index, 0..count as u32, scratch);
                batch.pass.write_instances(queue, 0, scratch);
                self.stats.uploaded_instances += scratch.len() as u32;
            }
            Sync::Nothing => {}
            Sync::StaleChunks => {
                // Neighbouring stale chunks go up in one write.
                let stale = |chunk: usize| index.chunk_version(chunk) > written_from;
                let mut chunk = 0;
                while chunk < index.chunk_count() {
                    if !stale(chunk) {
                        chunk += 1;
                        continue;
                    }
                    let first = chunk;
                    while chunk < index.chunk_count() && stale(chunk) {
                        chunk += 1;
                    }
                    let slots = index.chunk_slots(first).start..index.chunk_slots(chunk - 1).end;
                    composer.fill(index, slots.clone(), scratch);
                    batch
                        .pass
                        .write_instances(queue, slots.start as usize, scratch);
                    self.stats.uploaded_instances += scratch.len() as u32;
                }
            }
        }
        let world_aabb = (0..index.chunk_count())
            .filter_map(|chunk| index.chunk_aabb(chunk))
            .map(|aabb| transform_aabb(aabb, world))
            .reduce(|a, b| Aabb::new(a.min.min(b.min), a.max.max(b.max)));
        self.instanced.states.insert(
            key,
            InstancedState {
                world_aabb,
                ..current
            },
        );
        world_aabb
    }

    /// Queues, for every shadow slot, the slot ranges of each retained caster that the slot's
    /// frustum sees.
    pub(super) fn assign_instanced_shadow_draws(
        &mut self,
        scene: &Scene,
        shadow_frustums: &[Frustum; MAX_SHADOW_MAPS],
    ) {
        if self.shadow_count == 0 || self.instanced.casters.is_empty() {
            return;
        }
        let casters = std::mem::take(&mut self.instanced.casters);
        let worlds = scene.graph().world_matrices_slice();
        let mut ranges = std::mem::take(&mut self.instanced.ranges);
        for caster in &casters {
            let Some((mesh, frustum_culled)) = instances_of(scene, caster.key) else {
                continue;
            };
            let world = worlds
                .get(caster.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let index = mesh.index;
            for (slot, frustum) in shadow_frustums.iter().enumerate().take(self.shadow_count) {
                ranges.clear();
                if frustum_culled {
                    index.visible_slots(frustum, world, &mut ranges);
                } else {
                    ranges.push(0..mesh.count() as u32);
                }
                self.shadow_draws[slot].extend(ranges.iter().map(|range| ShadowBatchDraw {
                    key: caster.key,
                    range: range.clone(),
                    cutout: caster.cutout,
                }));
            }
        }
        self.instanced.ranges = ranges;
        self.instanced.casters = casters;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(index_id: u64, version: u64) -> InstancedState {
        InstancedState {
            index_id,
            version,
            geometry: GeoKey::Box,
            world: Mat4::IDENTITY,
            material: StandardMaterial::default(),
            receive_shadow: true,
            world_aabb: None,
        }
    }

    #[test]
    fn an_unchanged_mesh_writes_nothing_and_instance_writes_only_their_chunks() {
        let written = state(7, 3);
        assert_eq!(
            plan_sync(Some(&written), &state(7, 3), false),
            Sync::Nothing
        );
        assert_eq!(
            plan_sync(Some(&written), &state(7, 4), false),
            Sync::StaleChunks
        );
    }

    #[test]
    fn anything_baked_into_every_slot_rewrites_every_instance() {
        let written = state(7, 3);
        // A buffer that was never written, or was reallocated, holds nothing to keep.
        assert_eq!(plan_sync(None, &state(7, 3), false), Sync::Everything);
        assert_eq!(
            plan_sync(Some(&written), &state(7, 3), true),
            Sync::Everything
        );
        // A new spatial index puts every instance in a new slot.
        assert_eq!(
            plan_sync(Some(&written), &state(8, 3), false),
            Sync::Everything
        );

        let changes: [fn(&mut InstancedState); 4] = [
            |s| s.geometry = GeoKey::Sphere,
            |s| s.world = Mat4::from_translation(Vec3::X),
            |s| s.material.roughness += 0.25,
            |s| s.receive_shadow = false,
        ];
        for change in changes {
            let mut current = state(7, 3);
            change(&mut current);
            assert_eq!(
                plan_sync(Some(&written), &current, false),
                Sync::Everything,
                "{current:?}"
            );
        }
    }
}
