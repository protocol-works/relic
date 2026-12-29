//! Per-object previous-frame world-transform tracking (`InstancedMesh`, `BatchedMesh`, and
//! `SkinnedMesh`) with bounded frame-horizon eviction and zero steady-state heap churn, plus the
//! lazy depth-tested scene reactive mask pipelines (`1× R8Unorm`).

mod reactive;

use std::ops::Range;

use glam::{Mat4, Quat, Vec3};
use relic_core::InstanceBvh;
#[cfg(feature = "skinned")]
use relic_core::{DualQuat, NodeId};

#[cfg(feature = "water")]
pub(crate) use reactive::WaterReactiveInstance;
pub(crate) use reactive::{ReactiveMaskPass, ReactiveMesh, ReactiveMotion};

use crate::post::TaaPrevInstance;
#[cfg(feature = "skinned")]
use crate::skinned::MAX_GPU_JOINTS;
#[cfg(feature = "skinned")]
use crate::upload::BufferUploader;

/// Frames an unseen motion-history entry (`NodeId`, `InstancedMesh`, or `SkinnedMesh`) is retained
/// before automatic eviction so transient dynamic objects never accumulate unbounded memory.
pub(crate) const MOTION_EVICTION_HORIZON: u64 = 120;

/// Bitwise placement comparison of two [`TaaPrevInstance`] transforms (ignoring the fourth lanes of
/// `pos` and `scale`, which pack emissive and fog/wetness material parameters).
#[inline]
pub(crate) fn placed_differently(a: &TaaPrevInstance, b: &TaaPrevInstance) -> bool {
    let a: &[f32; 12] = bytemuck::cast_ref(a);
    let b: &[f32; 12] = bytemuck::cast_ref(b);
    let mut diff = 0_u32;
    for lane in 0..12 {
        let lanes = (a[lane] + 0.0).to_bits() ^ (b[lane] + 0.0).to_bits();
        diff |= if lane == 3 || lane == 7 { 0 } else { lanes };
    }
    diff != 0
}

#[inline]
fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
    ((a.x.to_bits() ^ b.x.to_bits())
        | (a.y.to_bits() ^ b.y.to_bits())
        | (a.z.to_bits() ^ b.z.to_bits()))
        == 0
}

#[inline]
fn mat4_bits_eq(a: &Mat4, b: &Mat4) -> bool {
    let ab: &[f32; 16] = a.as_ref();
    let bb: &[f32; 16] = b.as_ref();
    let mut diff = 0_u32;
    for i in 0..16 {
        diff |= ab[i].to_bits() ^ bb[i].to_bits();
    }
    diff == 0
}

/// Decomposes `world * local` into a [`TaaPrevInstance`] matching `InstancedMesh` GPU composition.
#[inline]
pub(crate) fn compose_prev_instance(world: Mat4, local: Mat4, geom_scale: Vec3) -> TaaPrevInstance {
    let m = if world == Mat4::IDENTITY {
        local
    } else {
        world * local
    };
    let (scale, rotation, pos) = m.to_scale_rotation_translation();
    let rotation = if rotation.is_finite() {
        rotation
    } else {
        Quat::IDENTITY
    };
    let scale = if scale.is_finite() {
        scale * geom_scale
    } else {
        Vec3::ZERO
    };
    TaaPrevInstance::from_trs(pos, scale, rotation)
}

/// Retained previous-frame local and world transforms of one `InstancedMesh` or `BatchedMesh` part.
#[derive(Debug)]
struct RetainedInstancedEntry {
    prev_world: Mat4,
    prev_geom_scale: Vec3,
    prev_index_id: u64,
    prev_version: u64,
    prev_local: Vec<Mat4>,
    last_seen_frame: u64,
}

/// Tracks per-instance and node-level previous transforms for `InstancedMesh` and `BatchedMesh`
/// batches with chunk-granular dirty inspection and bounded frame-horizon eviction.
#[derive(Debug, Default)]
pub(crate) struct InstancedMotionTracker {
    scene_id: u64,
    entries: crate::renderer::FastHashMap<crate::renderer::GeoKey, RetainedInstancedEntry>,
}

impl InstancedMotionTracker {
    /// Clears all retained entries when TAA is turned off or the active scene changes.
    pub(crate) fn reset(&mut self) {
        self.scene_id = 0;
        self.entries.clear();
    }

    /// Evicts entries unseen for more than [`MOTION_EVICTION_HORIZON`] frames.
    pub(crate) fn evict_stale(&mut self, frame: u64) {
        self.entries
            .retain(|_, e| frame.saturating_sub(e.last_seen_frame) <= MOTION_EVICTION_HORIZON);
    }

    /// Number of retained instanced batches currently tracked (for tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Compares visible slot `ranges` of `key` against last frame's node `prev_world` and
    /// per-instance `prev_local` matrices, invoking `emit_moved(slot, prev_instance)` in ascending
    /// GPU slot order for every visible instance that moved and updating the retained state in
    /// place with zero steady-state allocations.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes explicit scene id, batch key, spatial index, matrices, world transform, scale, visible ranges, and frame"
    )]
    pub(crate) fn record_visible(
        &mut self,
        scene_id: u64,
        key: crate::renderer::GeoKey,
        index: &InstanceBvh,
        matrices: &[Mat4],
        version: u64,
        world: Mat4,
        geom_scale: Vec3,
        visible_ranges: &[Range<u32>],
        frame: u64,
        mut emit_moved: impl FnMut(u32, TaaPrevInstance),
    ) -> bool {
        if self.scene_id != scene_id {
            self.entries.clear();
            self.scene_id = scene_id;
        }
        let Some(entry) = self.entries.get_mut(&key) else {
            self.entries.insert(
                key,
                RetainedInstancedEntry {
                    prev_world: world,
                    prev_geom_scale: geom_scale,
                    prev_index_id: index.id(),
                    prev_version: version,
                    prev_local: matrices.to_vec(),
                    last_seen_frame: frame,
                },
            );
            return false;
        };
        entry.last_seen_frame = frame;

        let world_same = mat4_bits_eq(&entry.prev_world, &world)
            && vec3_bits_eq(entry.prev_geom_scale, geom_scale);
        let index_same = entry.prev_index_id == index.id();
        let version_same = entry.prev_version == version;

        if world_same && index_same && version_same {
            return false;
        }

        let order = index.order();
        let order_len = order.len() as u32;
        let prev_world = entry.prev_world;
        let prev_geom_scale = entry.prev_geom_scale;
        let mut any_moved = false;

        if world_same && index_same && entry.prev_local.len() == matrices.len() {
            // Fast path (`Sync::StaleChunks`): only chunks modified after `prev_version` can hold
            // moved instances, avoiding O(N) scans on large mostly-static scatters.
            let prev_ver = entry.prev_version;
            let mut vis_idx = 0_usize;
            for chunk in 0..index.chunk_count() {
                if index.chunk_version(chunk) <= prev_ver {
                    continue;
                }
                let chunk_slots = index.chunk_slots(chunk);
                while vis_idx < visible_ranges.len()
                    && visible_ranges[vis_idx].end <= chunk_slots.start
                {
                    vis_idx += 1;
                }
                let mut probe = vis_idx;
                while probe < visible_ranges.len() && visible_ranges[probe].start < chunk_slots.end
                {
                    let start = visible_ranges[probe].start.max(chunk_slots.start);
                    let end = visible_ranges[probe]
                        .end
                        .min(chunk_slots.end)
                        .min(order_len);
                    for slot in start..end {
                        let inst_idx = order[slot as usize] as usize;
                        if let (Some(&old_local), Some(&new_local)) =
                            (entry.prev_local.get(inst_idx), matrices.get(inst_idx))
                            && !mat4_bits_eq(&old_local, &new_local)
                        {
                            let prev_inst =
                                compose_prev_instance(prev_world, old_local, prev_geom_scale);
                            let curr_inst = compose_prev_instance(world, new_local, geom_scale);
                            if placed_differently(&prev_inst, &curr_inst) {
                                emit_moved(slot, prev_inst);
                                any_moved = true;
                            }
                        }
                    }
                    probe += 1;
                }
                // Sync all authored matrices in this stale chunk (including off-camera ones) so
                // future frames stay exact if the camera turns toward them.
                let c_end = chunk_slots.end.min(order_len);
                for slot in chunk_slots.start..c_end {
                    let inst_idx = order[slot as usize] as usize;
                    if let (Some(dst), Some(&src)) =
                        (entry.prev_local.get_mut(inst_idx), matrices.get(inst_idx))
                    {
                        *dst = src;
                    }
                }
            }
            entry.prev_version = version;
            return any_moved;
        }

        // General path: node world matrix, spatial index, or instance count changed.
        for range in visible_ranges {
            let end = range.end.min(order_len);
            for slot in range.start..end {
                let inst_idx = order[slot as usize] as usize;
                let Some(&new_local) = matrices.get(inst_idx) else {
                    continue;
                };
                let Some(&old_local) = entry.prev_local.get(inst_idx) else {
                    continue;
                };
                if world_same && mat4_bits_eq(&old_local, &new_local) {
                    continue;
                }
                let prev_inst = compose_prev_instance(prev_world, old_local, prev_geom_scale);
                let curr_inst = compose_prev_instance(world, new_local, geom_scale);
                if placed_differently(&prev_inst, &curr_inst) {
                    emit_moved(slot, prev_inst);
                    any_moved = true;
                }
            }
        }

        entry.prev_world = world;
        entry.prev_geom_scale = geom_scale;
        entry.prev_index_id = index.id();
        entry.prev_version = version;
        entry.prev_local.clear();
        entry.prev_local.extend_from_slice(matrices);
        any_moved
    }

    /// Queries the previous-frame [`TaaPrevInstance`] of authored instance `inst_idx` on `key` for
    /// multi-LOD [`relic_core::InstancedMesh`] bucketing, returning `Some(prev)` when it moved
    /// relative to `curr_inst`. Call [`Self::commit_lod_part`] after emitting all tiers.
    pub(crate) fn check_lod_instance(
        &self,
        scene_id: u64,
        key: crate::renderer::GeoKey,
        inst_idx: usize,
        tier_geom_scale: Vec3,
        curr_inst: &TaaPrevInstance,
    ) -> Option<TaaPrevInstance> {
        if self.scene_id != scene_id {
            return None;
        }
        let entry = self.entries.get(&key)?;
        let &old_local = entry.prev_local.get(inst_idx)?;
        let prev_inst = compose_prev_instance(entry.prev_world, old_local, tier_geom_scale);
        placed_differently(&prev_inst, curr_inst).then_some(prev_inst)
    }

    /// Updates the retained previous-frame transforms for a multi-LOD `InstancedMesh` after all
    /// visible tiers have been emitted.
    pub(crate) fn commit_lod_part(
        &mut self,
        scene_id: u64,
        key: crate::renderer::GeoKey,
        index_id: u64,
        matrices: &[Mat4],
        version: u64,
        world: Mat4,
        base_geom_scale: Vec3,
        frame: u64,
    ) {
        if self.scene_id != scene_id {
            self.entries.clear();
            self.scene_id = scene_id;
        }
        match self.entries.get_mut(&key) {
            Some(entry) => {
                entry.last_seen_frame = frame;
                if !mat4_bits_eq(&entry.prev_world, &world)
                    || entry.prev_version != version
                    || entry.prev_index_id != index_id
                    || entry.prev_local.len() != matrices.len()
                {
                    entry.prev_world = world;
                    entry.prev_geom_scale = base_geom_scale;
                    entry.prev_index_id = index_id;
                    entry.prev_version = version;
                    entry.prev_local.clear();
                    entry.prev_local.extend_from_slice(matrices);
                }
            }
            None => {
                self.entries.insert(
                    key,
                    RetainedInstancedEntry {
                        prev_world: world,
                        prev_geom_scale: base_geom_scale,
                        prev_index_id: index_id,
                        prev_version: version,
                        prev_local: matrices.to_vec(),
                        last_seen_frame: frame,
                    },
                );
            }
        }
    }
}

/// Previous-frame skeletal joint palette stored per [`SkinnedMeshEntry`](relic_core::SkinnedMeshEntry).
#[cfg(feature = "skinned")]
#[derive(Debug)]
enum PrevSkinPalette {
    LinearBlend(Box<[[[f32; 4]; 4]; MAX_GPU_JOINTS]>),
    DualQuaternion(Box<[DualQuat; MAX_GPU_JOINTS]>),
}

#[cfg(feature = "skinned")]
#[derive(Debug)]
struct RetainedSkinnedEntry {
    prev_world: Mat4,
    prev_revision: u64,
    palette: PrevSkinPalette,
    last_seen_frame: u64,
}

/// One opaque [`relic_core::SkinnedMesh`] draw whose world transform or bone palette moved this
/// frame, paired with its uploaded `@group(2)` previous-palette pool slot.
#[cfg(feature = "skinned")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MovedSkinnedDraw {
    pub(crate) draw_index: usize,
    pub(crate) prev_pool_slot: usize,
    pub(crate) is_dqs: bool,
}

#[cfg(feature = "skinned")]
#[derive(Debug)]
struct PrevPaletteGpuSlot {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Tracks previous-frame world transforms and 64-bone joint palettes for [`relic_core::SkinnedMesh`]
/// nodes with zero per-frame heap allocations and bounded frame-horizon eviction.
#[cfg(feature = "skinned")]
#[derive(Debug, Default)]
pub(crate) struct SkinnedMotionTracker {
    scene_id: u64,
    entries: crate::renderer::FastHashMap<NodeId, RetainedSkinnedEntry>,
    moved_lbs_staging: Vec<[[[f32; 4]; 4]; MAX_GPU_JOINTS]>,
    moved_dqs_staging: Vec<[DualQuat; MAX_GPU_JOINTS]>,
    moved_draws: Vec<MovedSkinnedDraw>,
    lbs_pool: Vec<PrevPaletteGpuSlot>,
    dqs_pool: Vec<PrevPaletteGpuSlot>,
}

#[cfg(feature = "skinned")]
impl SkinnedMotionTracker {
    pub(crate) fn reset(&mut self) {
        self.scene_id = 0;
        self.entries.clear();
        self.moved_lbs_staging.clear();
        self.moved_dqs_staging.clear();
        self.moved_draws.clear();
        self.lbs_pool.clear();
        self.dqs_pool.clear();
    }

    pub(crate) fn begin_view(&mut self) {
        self.moved_lbs_staging.clear();
        self.moved_dqs_staging.clear();
        self.moved_draws.clear();
    }

    pub(crate) fn evict_stale(&mut self, frame: u64) {
        self.entries
            .retain(|_, e| frame.saturating_sub(e.last_seen_frame) <= MOTION_EVICTION_HORIZON);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Records an opaque `SkinnedMesh` drawn at `draw_index` of `SkinnedMeshPass` this view,
    /// returning `true` when its world transform or any skeletal bone matrix moved since last frame.
    pub(crate) fn record_lbs(
        &mut self,
        scene_id: u64,
        node: NodeId,
        node_world: Mat4,
        revision: u64,
        curr_joints: &[[[f32; 4]; 4]; MAX_GPU_JOINTS],
        draw_index: usize,
        frame: u64,
    ) -> bool {
        if self.scene_id != scene_id {
            self.entries.clear();
            self.scene_id = scene_id;
        }
        match self.entries.get_mut(&node) {
            Some(entry) => {
                entry.last_seen_frame = frame;
                let same_rev = entry.prev_revision == revision;
                entry.prev_revision = revision;
                if let PrevSkinPalette::LinearBlend(prev_joints) = &mut entry.palette {
                    let world_moved = !mat4_bits_eq(&entry.prev_world, &node_world);
                    let joints_moved =
                        bytemuck::bytes_of(&**prev_joints) != bytemuck::bytes_of(curr_joints);
                    entry.prev_world = node_world;
                    if same_rev && (world_moved || joints_moved) {
                        let slot = self.moved_lbs_staging.len();
                        self.moved_lbs_staging.push(**prev_joints);
                        **prev_joints = *curr_joints;
                        self.moved_draws.push(MovedSkinnedDraw {
                            draw_index,
                            prev_pool_slot: slot,
                            is_dqs: false,
                        });
                        return true;
                    }
                    if joints_moved {
                        **prev_joints = *curr_joints;
                    }
                    return false;
                }
                entry.prev_world = node_world;
                entry.palette = PrevSkinPalette::LinearBlend(Box::new(*curr_joints));
                false
            }
            None => {
                self.entries.insert(
                    node,
                    RetainedSkinnedEntry {
                        prev_world: node_world,
                        prev_revision: revision,
                        palette: PrevSkinPalette::LinearBlend(Box::new(*curr_joints)),
                        last_seen_frame: frame,
                    },
                );
                false
            }
        }
    }

    /// Dual-quaternion counterpart of [`Self::record_lbs`].
    pub(crate) fn record_dqs(
        &mut self,
        scene_id: u64,
        node: NodeId,
        node_world: Mat4,
        revision: u64,
        curr_dqs: &[DualQuat; MAX_GPU_JOINTS],
        draw_index: usize,
        frame: u64,
    ) -> bool {
        if self.scene_id != scene_id {
            self.entries.clear();
            self.scene_id = scene_id;
        }
        match self.entries.get_mut(&node) {
            Some(entry) => {
                entry.last_seen_frame = frame;
                let same_rev = entry.prev_revision == revision;
                entry.prev_revision = revision;
                if let PrevSkinPalette::DualQuaternion(prev_dqs) = &mut entry.palette {
                    let world_moved = !mat4_bits_eq(&entry.prev_world, &node_world);
                    let joints_moved =
                        bytemuck::bytes_of(&**prev_dqs) != bytemuck::bytes_of(curr_dqs);
                    entry.prev_world = node_world;
                    if same_rev && (world_moved || joints_moved) {
                        let slot = self.moved_dqs_staging.len();
                        self.moved_dqs_staging.push(**prev_dqs);
                        **prev_dqs = *curr_dqs;
                        self.moved_draws.push(MovedSkinnedDraw {
                            draw_index,
                            prev_pool_slot: slot,
                            is_dqs: true,
                        });
                        return true;
                    }
                    if joints_moved {
                        **prev_dqs = *curr_dqs;
                    }
                    return false;
                }
                entry.prev_world = node_world;
                entry.palette = PrevSkinPalette::DualQuaternion(Box::new(*curr_dqs));
                false
            }
            None => {
                self.entries.insert(
                    node,
                    RetainedSkinnedEntry {
                        prev_world: node_world,
                        prev_revision: revision,
                        palette: PrevSkinPalette::DualQuaternion(Box::new(*curr_dqs)),
                        last_seen_frame: frame,
                    },
                );
                false
            }
        }
    }

    pub(crate) fn moved_draws(&self) -> &[MovedSkinnedDraw] {
        &self.moved_draws
    }

    /// Uploads previous-frame joint palettes for all skinned meshes that moved this frame.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut BufferUploader<'_>,
        prev_bgl: &wgpu::BindGroupLayout,
    ) {
        while self.lbs_pool.len() < self.moved_lbs_staging.len() {
            let idx = self.lbs_pool.len();
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("relic-taa-prev-skin-lbs-ub-{idx}")),
                size: (MAX_GPU_JOINTS * 64) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("relic-taa-prev-skin-lbs-bg-{idx}")),
                layout: prev_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.lbs_pool
                .push(PrevPaletteGpuSlot { buffer, bind_group });
        }
        for (slot, joints) in self.lbs_pool.iter().zip(&self.moved_lbs_staging) {
            uploader.write_buffer(&slot.buffer, 0, bytemuck::bytes_of(joints));
        }

        while self.dqs_pool.len() < self.moved_dqs_staging.len() {
            let idx = self.dqs_pool.len();
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("relic-taa-prev-skin-dqs-ub-{idx}")),
                size: (MAX_GPU_JOINTS * std::mem::size_of::<DualQuat>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("relic-taa-prev-skin-dqs-bg-{idx}")),
                layout: prev_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.dqs_pool
                .push(PrevPaletteGpuSlot { buffer, bind_group });
        }
        for (slot, dqs) in self.dqs_pool.iter().zip(&self.moved_dqs_staging) {
            uploader.write_buffer(&slot.buffer, 0, bytemuck::bytes_of(dqs));
        }
    }

    pub(crate) fn prev_bind_group(&self, is_dqs: bool, slot: usize) -> Option<&wgpu::BindGroup> {
        if is_dqs {
            self.dqs_pool.get(slot).map(|s| &s.bind_group)
        } else {
            self.lbs_pool.get(slot).map(|s| &s.bind_group)
        }
    }
}

#[cfg(test)]
mod tests {
    use relic_core::{BoxGeometry, InstancedMesh, StandardMaterial};

    use super::*;

    #[test]
    fn instanced_motion_tracks_per_instance_moves_and_evicts_on_horizon() {
        let mut mesh = InstancedMesh::new(BoxGeometry::cube(1.0), StandardMaterial::default(), 4);
        for i in 0..4 {
            mesh.set_matrix_at(i, Mat4::from_translation(Vec3::new(i as f32, 0.0, 0.0)));
        }
        let key = crate::renderer::GeoKey::Box;
        let mut tracker = InstancedMotionTracker::default();
        let mut moved = Vec::new();

        // First sight records initial placements without reporting motion.
        let any = tracker.record_visible(
            1,
            key,
            mesh.spatial_index(),
            mesh.matrices(),
            mesh.version(),
            Mat4::IDENTITY,
            Vec3::ONE,
            std::slice::from_ref(&(0..4)),
            10,
            |slot, prev| moved.push((slot, prev)),
        );
        assert!(!any && moved.is_empty());

        // Static frame takes O(1) early-out.
        let any = tracker.record_visible(
            1,
            key,
            mesh.spatial_index(),
            mesh.matrices(),
            mesh.version(),
            Mat4::IDENTITY,
            Vec3::ONE,
            std::slice::from_ref(&(0..4)),
            11,
            |slot, prev| moved.push((slot, prev)),
        );
        assert!(!any && moved.is_empty());

        // Moving one instance records only that moved slot with its previous placement.
        mesh.set_matrix_at(2, Mat4::from_translation(Vec3::new(9.0, 0.0, 0.0)));
        let any = tracker.record_visible(
            1,
            key,
            mesh.spatial_index(),
            mesh.matrices(),
            mesh.version(),
            Mat4::IDENTITY,
            Vec3::ONE,
            std::slice::from_ref(&(0..4)),
            12,
            |slot, prev| moved.push((slot, prev)),
        );
        assert!(any);
        assert_eq!(moved.len(), 1);
        assert_eq!(
            moved[0].1,
            TaaPrevInstance::from_trs(Vec3::new(2.0, 0.0, 0.0), Vec3::ONE, Quat::IDENTITY)
        );

        // Bounded horizon eviction drops unseen batches cleanly.
        tracker.evict_stale(12 + MOTION_EVICTION_HORIZON);
        assert_eq!(tracker.len(), 1);
        tracker.evict_stale(12 + MOTION_EVICTION_HORIZON + 1);
        assert_eq!(tracker.len(), 0);
    }

    #[cfg(feature = "skinned")]
    #[test]
    fn skinned_motion_tracks_joint_and_world_deltas_and_evicts_on_horizon() {
        let mut graph = relic_core::SceneGraph::new();
        let node = graph.add_root("skin", relic_core::Transform::default());
        let mut tracker = SkinnedMotionTracker::default();
        let mut joints = [Mat4::IDENTITY.to_cols_array_2d(); MAX_GPU_JOINTS];

        assert!(!tracker.record_lbs(1, node, Mat4::IDENTITY, 1, &joints, 0, 5));
        assert!(!tracker.record_lbs(1, node, Mat4::IDENTITY, 1, &joints, 0, 6));

        joints[0] = Mat4::from_translation(Vec3::Y).to_cols_array_2d();
        tracker.begin_view();
        assert!(tracker.record_lbs(1, node, Mat4::IDENTITY, 1, &joints, 0, 7));
        assert_eq!(tracker.moved_draws().len(), 1);

        tracker.begin_view();
        assert!(!tracker.record_lbs(1, node, Mat4::IDENTITY, 1, &joints, 0, 8));
        assert!(tracker.moved_draws().is_empty());

        tracker.evict_stale(8 + MOTION_EVICTION_HORIZON + 1);
        assert_eq!(tracker.len(), 0);
    }
}
