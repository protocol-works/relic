//! Carries the prepared opaque mesh draws of one main view over to the next while nothing they
//! depend on changed.
//!
//! Preparing the opaque meshes of a view has two parts: collecting the visible entries of
//! [`relic_core::Scene::meshes`], and assigning them to instance ranges and draws. Both cost time
//! per visible mesh. The second still view in a row records what each part produced:
//!
//! - **Collection** is carried while the scene, its mesh entries, their world matrices and
//!   visibility, the scene textures, the outlined nodes, the camera, the target formats and the
//!   geometry batches are the same ([`ViewKey`]), and every material still resolves to the same
//!   textures and pipeline. The jitter of temporal anti-aliasing is not part of the camera: what
//!   any jitter saw stays collected, so the set settles after one jitter sequence.
//! - **Assignment** is carried when collection is, and the opaque meshes prepared outside the mesh
//!   cache (LODs, morphed, light-mapped, detailed or probe-lit meshes) are the same too.
//!
//! Anything else takes the full path. Offscreen views and stereo eyes never carry; they may run
//! between two main views, so the recorded instances are parked while a view is being prepared.
//! At most one view is kept, and it is dropped as soon as the scene or the camera differs.

use std::ops::Range;

use glam::Vec2;
use relic_core::{Camera, NodeId, Scene};

use super::batch_arena::BatchId;
use super::material_cache::MatTexId;
use super::scratch::{CachedOpaqueRef, MeshItem, PrepareScratch, VisibleCaster};
use super::{MeshDraw, Renderer};
use crate::mesh::{InstanceData, MeshPipelineKey, MeshShadingProfile};

/// What a view was prepared with, besides the mesh entries themselves.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewKey {
    scene_id: u64,
    /// Without jitter (already relative to `render_origin_bits`).
    camera: Camera,
    render_origin_bits: [u64; 3],
    formats_generation: u64,
    samples: u32,
    batch_eviction_gen: u64,
    shadow_casters: bool,
    /// While anything is outlined, the graph's stamp: an outline covers the children of a node, and
    /// a node can get another parent without moving.
    outline_graph: Option<u64>,
}

/// What the current view does with the recorded one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ViewReuse {
    /// Prepare everything and record nothing.
    #[default]
    None,
    /// Prepare everything, then record it.
    Record,
    /// The recorded collection stands for this view.
    Carry,
}

/// A material slot the recorded view drew with, and what it resolved to.
#[derive(Clone, Copy, Debug)]
struct UsedMaterial {
    slot: u32,
    tex: MatTexId,
    pipeline: MeshPipelineKey,
    profile: MeshShadingProfile,
}

/// The recorded instances of one batch while they are not in the batch.
#[derive(Debug)]
struct ParkedBatch {
    id: BatchId,
    len: usize,
    instances: Vec<InstanceData>,
}

/// The recorded view (see the module documentation).
#[derive(Debug, Default)]
pub(super) struct OpaqueReuse {
    /// Prepares every view in full, for the renderers that tests compare with.
    #[cfg(test)]
    disabled: bool,
    /// Whether the view being prepared may carry or record at all.
    eligible: bool,
    /// The view last prepared, recorded or not.
    last_key: Option<ViewKey>,
    this_view: ViewReuse,

    collected: bool,
    in_camera: Vec<bool>,
    visible: u32,
    outlined: Vec<NodeId>,
    /// Geometry slots in the order their batches were first drawn.
    geo_slots: Vec<u32>,
    materials: Vec<UsedMaterial>,
    /// Visible cached entries that are not opaque, ascending.
    blended: Vec<u32>,
    opaque: Vec<CachedOpaqueRef>,
    has_textured_opaque: bool,

    assigned: bool,
    /// Whether the recorded instances and casters are here rather than in the live view.
    parked: bool,
    batches: Vec<ParkedBatch>,
    casters: Vec<VisibleCaster>,
    draws: Vec<MeshDraw>,
    outline_draws: Vec<(BatchId, Range<u32>)>,
    /// Opaque meshes prepared outside the mesh cache.
    items: Vec<MeshItem>,
    /// Whether `items` are those of the current view, so that recording them pays.
    items_settled: bool,
    motion_stamp: Option<u64>,
}

/// Whether two uncached opaque meshes contribute the same to a view.
fn same_item(a: &MeshItem, b: &MeshItem) -> bool {
    let MeshItem {
        node,
        batch_id,
        key,
        batch_order,
        instance,
        pipeline,
        profile,
        pipeline_bucket,
        tex,
        depth_bucket,
        solid,
        alpha_masked,
        cast_shadow,
        frustum_culled,
        world_aabb,
        outlined,
    } = a;
    *node == b.node
        && *batch_id == b.batch_id
        && *batch_order == b.batch_order
        && *key == b.key
        && bytemuck::bytes_of(instance) == bytemuck::bytes_of(&b.instance)
        && *pipeline == b.pipeline
        && *profile == b.profile
        && *pipeline_bucket == b.pipeline_bucket
        && *tex == b.tex
        && *depth_bucket == b.depth_bucket
        && [
            *solid,
            *alpha_masked,
            *cast_shadow,
            *frustum_culled,
            *outlined,
        ] == [
            b.solid,
            b.alpha_masked,
            b.cast_shadow,
            b.frustum_culled,
            b.outlined,
        ]
        && *world_aabb == b.world_aabb
}

impl OpaqueReuse {
    /// Entries that were visible in the recorded view, when `scene` is seen through the same
    /// camera: a view that differs only by jitter draws them as well.
    pub(super) fn carried_visibility(
        &self,
        scene: &Scene,
        camera: &Camera,
        origin_bits: [u64; 3],
    ) -> Option<&[bool]> {
        let key = self.last_key.as_ref()?;
        (self.eligible
            && self.collected
            && key.scene_id == scene.id()
            && key.render_origin_bits == origin_bits
            && key.camera == camera.with_jitter(Vec2::ZERO))
        .then_some(self.in_camera.as_slice())
    }

    /// Whether the recorded collection stands for the current view.
    #[inline]
    pub(super) fn carries(&self) -> bool {
        self.this_view == ViewReuse::Carry
    }

    /// Recorded visible entries that are not opaque, ascending.
    #[inline]
    pub(super) fn blended(&self) -> &[u32] {
        &self.blended
    }

    /// How many cached mesh entries the recorded view drew.
    #[inline]
    pub(super) fn visible(&self) -> u32 {
        self.visible
    }
}

impl Renderer {
    /// Starts a view: puts the recorded instances out of reach of whatever is prepared next.
    /// Call it before the batches are cleared. `eligible` is whether the view is the main one,
    /// seen by a single eye.
    pub(super) fn begin_opaque_reuse_view(&mut self, eligible: bool) {
        let reuse = &mut self.opaque_reuse;
        #[cfg(test)]
        let eligible = eligible && !reuse.disabled;
        reuse.eligible = eligible;
        reuse.this_view = ViewReuse::None;
        if !reuse.assigned || reuse.parked {
            return;
        }
        for parked in &mut reuse.batches {
            if let Some(batch) = self.batches.get_id_mut(parked.id) {
                std::mem::swap(&mut batch.instances, &mut parked.instances);
                parked.instances.truncate(parked.len);
            }
        }
        std::mem::swap(&mut reuse.casters, &mut self.scratch.visible_casters);
        reuse.parked = true;
    }

    /// Forgets the recorded assignment, giving its buffers back to the batches.
    fn drop_recorded_assignment(&mut self, scratch: &mut PrepareScratch) {
        let reuse = &mut self.opaque_reuse;
        if reuse.assigned && reuse.parked {
            for parked in &mut reuse.batches {
                if let Some(batch) = self.batches.get_id_mut(parked.id)
                    && batch.instances.is_empty()
                {
                    parked.instances.clear();
                    std::mem::swap(&mut batch.instances, &mut parked.instances);
                }
            }
            if scratch.visible_casters.is_empty() {
                reuse.casters.clear();
                std::mem::swap(&mut reuse.casters, &mut scratch.visible_casters);
            }
        }
        reuse.assigned = false;
        reuse.parked = false;
        reuse.batches.clear();
    }

    /// Decides whether the recorded collection stands for this view, once the mesh cache has been
    /// synchronized with `scene`. Marks its batches and materials as used when it does.
    pub(super) fn begin_mesh_collection(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (scene, camera): (&Scene, &Camera),
        shadow_casters: bool,
        frame: u64,
        scratch: &mut PrepareScratch,
    ) {
        let key = ViewKey {
            scene_id: scene.id(),
            camera: camera.with_jitter(Vec2::ZERO),
            render_origin_bits: self.floating_origin.active_origin.normalized_bits(),
            formats_generation: self.formats_generation,
            samples: self.formats.samples,
            batch_eviction_gen: self.batches.eviction_generation(),
            shadow_casters,
            outline_graph: (!scene.outlined_nodes().is_empty())
                .then(|| scene.graph().placement_stamp()),
        };
        let still = self.opaque_reuse.eligible
            && scratch.mesh_cache.unchanged_this_view
            && self.opaque_reuse.last_key == Some(key)
            && scene.outlined_nodes() == self.opaque_reuse.outlined;
        self.opaque_reuse.last_key = self.opaque_reuse.eligible.then_some(key);
        if still
            && self.opaque_reuse.collected
            && self.opaque_reuse.in_camera == scratch.mesh_cache.in_camera
            && self.touch_recorded(device, queue, scene, frame, scratch)
        {
            self.opaque_reuse.this_view = ViewReuse::Carry;
            return;
        }
        self.drop_recorded_assignment(scratch);
        let reuse = &mut self.opaque_reuse;
        reuse.collected = false;
        // A view without opaque meshes records none, and must not find those of an older view.
        reuse.opaque.clear();
        reuse.outlined.clear();
        reuse.outlined.extend_from_slice(scene.outlined_nodes());
        if still {
            reuse.this_view = ViewReuse::Record;
        }
    }

    /// Stamps the recorded batches, materials and textures as used this frame. `false` when one
    /// is gone or resolves differently.
    fn touch_recorded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        frame: u64,
        scratch: &mut PrepareScratch,
    ) -> bool {
        let cache = &mut scratch.mesh_cache;
        let view_gen = cache.view_gen;
        let mut reordered = false;
        for &slot in &self.opaque_reuse.geo_slots {
            let gs = &mut cache.geo_slots[slot as usize];
            let Some((id, order)) = gs.batch_id.and_then(|id| {
                self.batches
                    .touch_existing(id, &mut self.batch_order, frame)
                    .map(|order| (id, order))
            }) else {
                return false;
            };
            reordered |= gs.view_batch != (id, order);
            gs.view_batch = (id, order);
            gs.last_touched_view = view_gen;
        }
        for i in 0..self.opaque_reuse.materials.len() {
            let used = self.opaque_reuse.materials[i];
            let ms = &mut cache.mat_slots[used.slot as usize];
            let saved_fp = ms.max_footprint_px;
            let now = self.touch_cached_mat_slot(device, queue, scene, ms, view_gen, frame);
            if (now.tex, now.pipeline, now.profile) != (used.tex, used.pipeline, used.profile) {
                return false;
            }
            self.record_mat_tex_demand(now.tex, saved_fp, frame);
        }
        if reordered {
            // Meshes prepared outside the cache touched their batches in between when recorded.
            for item in &mut self.opaque_reuse.opaque {
                let meta = cache.entries[item.entry_idx as usize];
                item.batch_order = cache.geo_slots[meta.geo_slot as usize].view_batch.1 as u32;
            }
            self.drop_recorded_assignment(scratch);
        }
        true
    }

    /// Records what the mesh cache collected for this view, `visible` entries, if it is worth it.
    pub(super) fn end_mesh_collection(&mut self, visible: u32, scratch: &mut PrepareScratch) {
        let reuse = &mut self.opaque_reuse;
        if reuse.this_view != ViewReuse::Record {
            return;
        }
        let cache = &scratch.mesh_cache;
        reuse.visible = visible;
        reuse.in_camera.clear();
        reuse.in_camera.extend_from_slice(&cache.in_camera);
        std::mem::swap(&mut reuse.blended, &mut scratch.blended);
        reuse.geo_slots.clear();
        reuse.geo_slots.extend(
            (0_u32..)
                .zip(&cache.geo_slots)
                .filter(|(_, gs)| gs.last_touched_view == cache.view_gen)
                .map(|(slot, _)| slot),
        );
        reuse
            .geo_slots
            .sort_unstable_by_key(|&slot| cache.geo_slots[slot as usize].view_batch.1);
        reuse.materials.clear();
        reuse
            .materials
            .extend((0_u32..).zip(&cache.mat_slots).filter_map(|(slot, ms)| {
                let res = ms
                    .resolved
                    .filter(|_| ms.last_touched_view == cache.view_gen)?;
                Some(UsedMaterial {
                    slot,
                    tex: res.tex,
                    pipeline: res.pipeline,
                    profile: res.profile,
                })
            }));
        reuse.has_textured_opaque = scratch.has_textured_opaque;
        reuse.collected = true;
    }

    /// Puts the recorded assignment into the view. Otherwise returns `false`, with whatever was
    /// carried of the collection handed to the full path.
    pub(super) fn carry_opaque_assignment(&mut self, scratch: &mut PrepareScratch) -> bool {
        let eviction_gen = self.batches.eviction_generation();
        let reuse = &mut self.opaque_reuse;
        if !reuse.carries() {
            reuse.items_settled = true;
            return false;
        }
        reuse.items_settled = reuse.items.len() == scratch.opaque.len()
            && reuse
                .items
                .iter()
                .zip(&scratch.opaque)
                .all(|(a, b)| same_item(a, b));
        let same_batches = reuse
            .last_key
            .is_some_and(|key| key.batch_eviction_gen == eviction_gen);
        if !(reuse.assigned
            && reuse.parked
            && reuse.items_settled
            && same_batches
            && self.motion.carry_view(reuse.motion_stamp))
        {
            std::mem::swap(&mut reuse.opaque, &mut scratch.opaque_cached);
            scratch.has_textured_opaque |= reuse.has_textured_opaque;
            self.drop_recorded_assignment(scratch);
            return false;
        }
        for parked in &mut reuse.batches {
            if let Some(batch) = self.batches.get_id_mut(parked.id) {
                std::mem::swap(&mut batch.instances, &mut parked.instances);
                batch.carried_len = Some(parked.len);
                self.stats.reused_instances += parked.len as u32;
            }
        }
        std::mem::swap(&mut reuse.casters, &mut scratch.visible_casters);
        reuse.parked = false;
        self.opaque_draws.extend_from_slice(&reuse.draws);
        self.outline_mesh_draws
            .extend_from_slice(&reuse.outline_draws);
        true
    }

    /// Records the assignment the full path just made: the opaque and outline draws from
    /// `first_draw` and `first_outline` on, and the instances in every batch.
    pub(super) fn record_opaque_assignment(
        &mut self,
        first_draw: usize,
        first_outline: usize,
        scratch: &mut PrepareScratch,
    ) {
        let eviction_gen = self.batches.eviction_generation();
        let reuse = &mut self.opaque_reuse;
        if reuse.this_view == ViewReuse::None {
            return;
        }
        std::mem::swap(&mut reuse.opaque, &mut scratch.opaque_cached);
        reuse.items.clear();
        reuse.items.extend_from_slice(&scratch.opaque);
        let same_batches = reuse
            .last_key
            .is_some_and(|key| key.batch_eviction_gen == eviction_gen);
        let Some(motion_stamp) = self
            .motion
            .still_view()
            .filter(|_| reuse.items_settled && same_batches)
        else {
            return;
        };
        reuse.draws.clear();
        reuse
            .draws
            .extend_from_slice(&self.opaque_draws[first_draw..]);
        reuse.outline_draws.clear();
        reuse
            .outline_draws
            .extend_from_slice(&self.outline_mesh_draws[first_outline..]);
        reuse.batches.clear();
        for &id in &self.batch_order {
            if let Some(batch) = self.batches.get_id_mut(id)
                && !batch.instances.is_empty()
            {
                let len = batch.instances.len();
                batch.carried_len = Some(len);
                batch.resident = None;
                reuse.batches.push(ParkedBatch {
                    id,
                    len,
                    instances: Vec::new(),
                });
            }
        }
        reuse.motion_stamp = motion_stamp;
        reuse.assigned = true;
        reuse.parked = false;
    }
}

#[cfg(test)]
mod tests;
