//! Previous-frame placements of opaque meshes (`MeshEntry`, `LodEntry`, `InstancedMesh`,
//! `BatchedMesh`, and `SkinnedMesh`) for the temporal anti-aliasing velocity prepass, and built-in
//! scene reactive mask stamping (`Water`, transmissive glass, alpha-blended meshes/sprites/points,
//! and thin cutouts that move or sway).

use std::ops::Range;

use glam::{Mat4, Vec3};
use relic_core::{Camera, InstanceBvh, NodeId, Scene};

use super::batch_arena::BatchId;
use super::geo_key::GeoKey;
use super::material_cache::MatTexId;
#[cfg(feature = "skinned")]
use super::scratch::SkinnedPaletteUniforms;
use super::taa_signature::ContentWatch;
use super::{MeshDraw, Renderer, SortedDraw, TransmissiveDraw};
use crate::mesh::InstanceData;
#[cfg(feature = "skinned")]
use crate::motion::SkinnedMotionTracker;
#[cfg(feature = "water")]
use crate::motion::WaterReactiveInstance;
use crate::motion::{
    InstancedMotionTracker, MOTION_EVICTION_HORIZON, ReactiveMaskPass, ReactiveMesh,
    placed_differently,
};
use crate::post::{EffectComposer, TaaPrevInstance};

/// Previous placements of one batch, indexed like its instance buffer.
#[derive(Debug, Default)]
struct BatchMotion {
    prev: Vec<TaaPrevInstance>,
    /// Instance indices that moved this frame, ascending.
    moved: Vec<u32>,
    buffer: Option<wgpu::Buffer>,
    /// Whether `buffer` already holds valid finite data across its allocated capacity so sparse
    /// moved-run writes need not touch unmoved slots.
    initialized_len: usize,
    last_used_frame: u64,
    used: bool,
}

/// Dense per-node placement recorded for a single frame stamp (one cache line).
#[derive(Clone, Copy, Debug)]
struct RecordedPlacement {
    /// `0` where nothing was ever recorded.
    stamp: u64,
    node: NodeId,
    placement: TaaPrevInstance,
}

/// Per-node, per-instanced-batch, and per-skinned-character previous-frame state plus reactive mask
/// pipelines.
#[derive(Debug, Default)]
pub(super) struct MotionHistory {
    enabled: bool,
    scene_id: u64,
    frame: u64,
    /// Stamp of entries valid in `prev`.
    prev_stamp: u64,
    /// Stamp of entries valid in `cur`.
    cur_stamp: u64,
    /// Next monotonic non-zero stamp.
    next_stamp: u64,
    /// Highest `NodeId::index()` recorded in the current view, for bounded vector shrinking.
    max_cur_node_idx: usize,
    /// Placements drawn last frame, densely indexed by `NodeId::index()`.
    prev: Vec<RecordedPlacement>,
    /// Placements drawn this frame, densely indexed by `NodeId::index()`.
    cur: Vec<RecordedPlacement>,
    batches: super::FastHashMap<GeoKey, BatchMotion>,
    /// Batch keys that recorded at least one moved instance in the current view.
    dirty_batches: Vec<GeoKey>,
    /// Per-instance previous-frame transform tracker for `InstancedMesh` and `BatchedMesh`.
    pub(super) instanced: InstancedMotionTracker,
    /// Previous-frame world & 64-bone palette tracker for `SkinnedMesh`.
    #[cfg(feature = "skinned")]
    pub(super) skinned: SkinnedMotionTracker,
    /// The films of this view and of the last frame.
    films: super::FastHashMap<NodeId, Film>,
    films_last: super::FastHashMap<NodeId, Film>,
    /// Instances of each batch that are films and not as they were last frame, ascending.
    restless: super::FastHashMap<BatchId, Vec<u32>>,
    /// The batches of the instances last uploaded for [`MotionHistory::films_left`].
    left: Vec<BatchId>,
    /// Lazy depth-tested scene reactive mask pipelines.
    pub(super) reactive_mask: ReactiveMaskPass,
    /// Whether any mesh drawn this view moved since the last frame.
    moved: bool,
    /// Whether an `InstancedMesh` or `BatchedMesh` was rewritten this frame.
    changed: bool,
    /// The scene as last frame left it, to compare with this frame.
    content: ContentWatch,
}

/// How a film was drawn: a see-through mesh without depth writes.
#[derive(Clone, Copy, Debug)]
struct Film {
    batch: BatchId,
    tex: MatTexId,
    instance: InstanceData,
    /// Whether it was drawn just so the frame before.
    still: bool,
}

impl Film {
    fn drawn_as(&self, other: &Self) -> bool {
        (self.batch, self.tex) == (other.batch, other.tex)
            && bytemuck::bytes_of(&self.instance) == bytemuck::bytes_of(&other.instance)
    }
}

/// Runs of consecutive indices in `sorted` that fall inside `range`.
pub(super) fn runs_within(
    sorted: &[u32],
    range: Range<u32>,
) -> impl Iterator<Item = Range<u32>> + '_ {
    let first = sorted.partition_point(|&i| i < range.start);
    let last = sorted.partition_point(|&i| i < range.end);
    let inside = &sorted[first..last];
    let mut at = 0;
    std::iter::from_fn(move || {
        let start = *inside.get(at)?;
        let mut end = start + 1;
        at += 1;
        while inside.get(at) == Some(&end) {
            end += 1;
            at += 1;
        }
        Some(start..end)
    })
}

impl MotionHistory {
    fn bump_cur_stamp(&mut self) {
        self.next_stamp = self.next_stamp.wrapping_add(1);
        if self.next_stamp == 0 {
            self.next_stamp = 1;
            self.prev.clear();
            self.cur.clear();
        }
        self.cur_stamp = self.next_stamp;
    }

    #[inline]
    pub(super) const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Starts a frame: this frame's instances become the previous ones. Turning TAA off frees
    /// everything immediately.
    pub(super) fn begin_frame(&mut self, enabled: bool) {
        if !enabled {
            if self.enabled {
                *self = Self::default();
            }
            return;
        }
        self.enabled = true;
        self.frame = self.frame.wrapping_add(1);
        self.changed = false;
        // Shrink dense node vectors if transient high-index nodes were deleted long ago.
        let active_bound = self.max_cur_node_idx.saturating_add(1);
        if self.cur.len() > active_bound.max(1024) * 4 {
            self.cur.truncate(active_bound);
            self.cur.shrink_to(active_bound.max(1024));
        }
        self.prev_stamp = self.cur_stamp;
        std::mem::swap(&mut self.prev, &mut self.cur);
        std::mem::swap(&mut self.films_last, &mut self.films);
        self.bump_cur_stamp();

        let frame = self.frame;
        self.batches.retain(|_, b| {
            b.used || frame.saturating_sub(b.last_used_frame) <= MOTION_EVICTION_HORIZON
        });
        self.instanced.evict_stale(frame);
        #[cfg(feature = "skinned")]
        self.skinned.evict_stale(frame);
    }

    /// Starts one view of the frame. Offscreen views are drawn before the main view, so what the
    /// last view recorded is what the main view drew.
    pub(super) fn begin_view(&mut self) {
        if !self.enabled {
            return;
        }
        self.bump_cur_stamp();
        self.moved = false;
        self.films.clear();
        self.restless.retain(|_, slots| {
            let used = !slots.is_empty();
            slots.clear();
            used
        });
        self.max_cur_node_idx = 0;
        #[cfg(feature = "skinned")]
        self.skinned.begin_view();
        for key in self.dirty_batches.drain(..) {
            if let Some(batch) = self.batches.get_mut(&key) {
                batch.prev.clear();
                batch.moved.clear();
                batch.used = false;
            }
        }
    }

    /// Drops previous-frame object-space placements after a floating-origin recenter so static
    /// geometry relies on the origin-shifted TAA camera reprojection instead of emitting a fake
    /// object velocity spike.
    pub(super) fn reset_for_origin_shift(&mut self) {
        if !self.enabled {
            return;
        }
        self.prev_stamp = 0;
        self.films_last.clear();
        self.instanced.reset();
        #[cfg(feature = "skinned")]
        self.skinned.reset();
    }

    /// Ensures cross-scene `NodeId` slots never alias when a renderer switches scenes without an
    /// explicit history reset.
    pub(super) fn check_scene(&mut self, scene_id: u64) {
        if !self.enabled {
            return;
        }
        if self.scene_id != 0 && self.scene_id != scene_id {
            self.prev_stamp = 0;
            self.films_last.clear();
            self.instanced.reset();
            #[cfg(feature = "skinned")]
            self.skinned.reset();
        }
        self.scene_id = scene_id;
    }

    /// Names the placements recorded in the current view, for [`Self::carry_view`]: `Some(None)`
    /// while TAA is off, and `None` if a mesh moved, because the next view must record it again.
    pub(super) fn still_view(&self) -> Option<Option<u64>> {
        (!(self.enabled && self.moved)).then_some(self.enabled.then_some(self.cur_stamp))
    }

    /// Lets the placements of view `stamp` stand for the current view, instead of recording equal
    /// ones again.
    pub(super) fn carry_view(&mut self, stamp: Option<u64>) -> bool {
        if !self.enabled {
            return true;
        }
        if stamp != Some(self.prev_stamp) {
            return false;
        }
        std::mem::swap(&mut self.prev, &mut self.cur);
        self.cur_stamp = self.prev_stamp;
        self.prev_stamp = 0;
        true
    }

    /// Notes a change that motion vectors do not carry completely (such as shadows/reflections of
    /// an updated `InstancedMesh`).
    pub(super) fn note_change(&mut self) {
        self.changed |= self.enabled;
    }

    /// Records that `draw` shows the single mesh `node` as `instance`, if it is a film.
    pub(super) fn record_film(&mut self, node: NodeId, draw: &MeshDraw, instance: InstanceData) {
        if !self.enabled || !is_film(draw) {
            return;
        }
        let mut film = Film {
            batch: draw.batch_id,
            tex: draw.tex,
            instance,
            still: false,
        };
        film.still = (self.films_last.get(&node)).is_some_and(|last| last.drawn_as(&film));
        if !film.still {
            let slots = self.restless.entry(draw.batch_id).or_default();
            slots.push(draw.range.start);
        }
        self.films.insert(node, film);
    }

    /// The films of the last frame that are gone or no longer as they were, whose places need a mark of
    /// their own: the last mask has one in full only of films that were not still then either, and
    /// does not count in a frame that marks nothing.
    fn films_left(&self) -> impl Iterator<Item = &Film> + '_ {
        self.films_last
            .iter()
            .filter(|(node, last)| match self.films.get(node) {
                Some(now) => last.still && !now.still,
                None => true,
            })
            .map(|(_, last)| last)
    }

    /// Runs of the instances of `draw` that moved this frame.
    fn moved_runs(&self, draw: &MeshDraw) -> impl Iterator<Item = Range<u32>> + '_ {
        let moved = self.batches.get(&draw.key).map_or(&[][..], |b| &b.moved);
        runs_within(moved, draw.range.clone())
    }

    /// Whether this frame moved a mesh the main view draws, and whether `scene` changed since
    /// the last frame.
    fn frame_changes(&mut self, scene: &Scene) -> (bool, bool) {
        if !self.enabled {
            return (false, false);
        }
        let content = self.content.observe(scene);
        (self.moved, self.changed || content)
    }

    fn push_moved_batch_slot(&mut self, key: GeoKey, slot: u32, prev: TaaPrevInstance) {
        self.moved = true;
        let frame = self.frame;
        let batch = self.batches.entry(key).or_default();
        batch.last_used_frame = frame;
        if !batch.used {
            batch.used = true;
            self.dirty_batches.push(key);
        }
        let idx = slot as usize;
        if batch.prev.len() <= idx {
            batch.prev.resize(idx + 1, prev);
        } else {
            batch.prev[idx] = prev;
        }
        if batch.moved.last().is_none_or(|&last| last < slot) {
            batch.moved.push(slot);
        } else if let Err(pos) = batch.moved.binary_search(&slot) {
            batch.moved.insert(pos, slot);
        }
    }

    /// Records that instance `index` of batch `key` draws `node` with `instance` this frame.
    pub(super) fn record(
        &mut self,
        key: GeoKey,
        index: u32,
        node: NodeId,
        instance: &InstanceData,
    ) {
        if !self.enabled {
            return;
        }
        let now = TaaPrevInstance::of(instance);
        let node_idx = node.index();
        self.max_cur_node_idx = self.max_cur_node_idx.max(node_idx);
        let (prev, cur_inst, moved) = match self.prev.get(node_idx) {
            Some(last) if last.stamp == self.prev_stamp && last.node == node => {
                let moved = placed_differently(&last.placement, &now);
                (
                    last.placement,
                    if moved { now } else { last.placement },
                    moved,
                )
            }
            _ => (now, now, false),
        };
        if self.cur.len() <= node_idx {
            let nothing = RecordedPlacement {
                stamp: 0,
                node,
                placement: now,
            };
            self.cur.resize(node_idx + 1, nothing);
        }
        self.cur[node_idx] = RecordedPlacement {
            stamp: self.cur_stamp,
            node,
            placement: cur_inst,
        };
        if moved {
            self.push_moved_batch_slot(key, index, prev);
        }
    }

    /// Records per-instance and node-level motion for a retained `InstancedMesh` or `BatchedMesh`
    /// part drawn on the main view.
    pub(super) fn record_instanced_part(
        &mut self,
        scene_id: u64,
        key: GeoKey,
        index: &InstanceBvh,
        matrices: &[Mat4],
        version: u64,
        world: Mat4,
        geom_scale: Vec3,
        visible_ranges: &[Range<u32>],
    ) {
        if !self.enabled {
            return;
        }
        let frame = self.frame;
        let mut instanced = std::mem::take(&mut self.instanced);
        instanced.record_visible(
            scene_id,
            key,
            index,
            matrices,
            version,
            world,
            geom_scale,
            visible_ranges,
            frame,
            |slot, prev| self.push_moved_batch_slot(key, slot, prev),
        );
        self.instanced = instanced;
    }

    /// Records a single visible instance of a multi-LOD `InstancedMesh` bucketed into `tier_key`
    /// at `tier_slot`.
    pub(super) fn record_instanced_lod_slot(
        &mut self,
        scene_id: u64,
        part_key: GeoKey,
        tier_key: GeoKey,
        inst_idx: usize,
        tier_slot: u32,
        tier_geom_scale: Vec3,
        curr_instance: &InstanceData,
    ) {
        if !self.enabled {
            return;
        }
        let curr = TaaPrevInstance::of(curr_instance);
        if let Some(prev) =
            self.instanced
                .check_lod_instance(scene_id, part_key, inst_idx, tier_geom_scale, &curr)
        {
            self.push_moved_batch_slot(tier_key, tier_slot, prev);
        }
    }

    /// Commits retained matrices for a multi-LOD `InstancedMesh` after all tiers are emitted.
    pub(super) fn commit_instanced_lod_part(
        &mut self,
        scene_id: u64,
        part_key: GeoKey,
        index_id: u64,
        matrices: &[Mat4],
        version: u64,
        world: Mat4,
        base_geom_scale: Vec3,
    ) {
        if !self.enabled {
            return;
        }
        self.instanced.commit_lod_part(
            scene_id,
            part_key,
            index_id,
            matrices,
            version,
            world,
            base_geom_scale,
            self.frame,
        );
    }

    /// Records an opaque `SkinnedMesh` drawn at `draw_index` of `SkinnedMeshPass` on the main view.
    #[cfg(feature = "skinned")]
    pub(super) fn record_skinned(
        &mut self,
        scene_id: u64,
        node: NodeId,
        node_world: Mat4,
        revision: u64,
        uniforms: &SkinnedPaletteUniforms,
        draw_index: usize,
    ) {
        if !self.enabled {
            return;
        }
        let moved = match uniforms {
            SkinnedPaletteUniforms::LinearBlend(u) => self.skinned.record_lbs(
                scene_id, node, node_world, revision, &u.joints, draw_index, self.frame,
            ),
            SkinnedPaletteUniforms::DualQuaternion(u) => self.skinned.record_dqs(
                scene_id, node, node_world, revision, &u.joints, draw_index, self.frame,
            ),
        };
        self.moved |= moved;
    }

    /// Whether any opaque mesh moved since the previous frame.
    #[cfg(feature = "xr")]
    #[inline]
    pub(super) const fn has_moved(&self) -> bool {
        self.enabled && self.moved
    }

    /// Uploads recorded previous-frame transforms for moved batches directly via `queue`.
    #[cfg(feature = "xr")]
    pub(super) fn upload_with_queue(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload(device, &mut uploader, None);
    }

    /// Returns the uploaded previous-instance buffer and ascending moved instance indices for
    /// batch `key` when at least one instance in that batch moved this frame.
    #[cfg(feature = "xr")]
    pub(super) fn moved_batch(&self, key: &GeoKey) -> Option<(&wgpu::Buffer, &[u32])> {
        let batch = self.batches.get(key)?;
        if batch.moved.is_empty() {
            return None;
        }
        let buf = batch.buffer.as_ref()?;
        Some((buf, batch.moved.as_slice()))
    }

    /// Uploads the recorded placements of batches (and skeletal palettes) with motion.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        uploader: &mut crate::upload::BufferUploader<'_>,
        prev_skin_bgl: Option<&wgpu::BindGroupLayout>,
    ) {
        let stride = std::mem::size_of::<TaaPrevInstance>();
        for key in &self.dirty_batches {
            let Some(batch) = self.batches.get_mut(key) else {
                continue;
            };
            if batch.moved.is_empty() {
                continue;
            }
            let prev_len = batch.prev.len();
            let needed_bytes = (prev_len * stride) as u64;
            let fits = batch
                .buffer
                .as_ref()
                .is_some_and(|b| b.size() >= needed_bytes);
            if !fits {
                batch.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("relic-taa-prev-instances"),
                    size: needed_bytes.next_power_of_two().max(256),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                batch.initialized_len = 0;
            }
            if let Some(buffer) = &batch.buffer {
                if batch.initialized_len < prev_len {
                    uploader.write_buffer(buffer, 0, bytemuck::cast_slice(&batch.prev));
                    batch.initialized_len = prev_len;
                } else {
                    for run in runs_within(&batch.moved, 0..prev_len as u32) {
                        let offset = u64::from(run.start) * stride as u64;
                        let slice = &batch.prev[run.start as usize..run.end as usize];
                        uploader.write_buffer(buffer, offset, bytemuck::cast_slice(slice));
                    }
                }
            }
        }
        #[cfg(feature = "skinned")]
        if !self.skinned.moved_draws().is_empty()
            && let Some(bgl) = prev_skin_bgl
        {
            self.skinned.upload(device, uploader, bgl);
        }
        #[cfg(not(feature = "skinned"))]
        let _ = prev_skin_bgl;
    }
}

/// Whether a see-through `draw` is of [`Film`]s. A mesh that writes depth hides from TAA what moves
/// behind it, and those that change their shape or keep their instances in a batch of their own are
/// not recorded.
fn is_film(draw: &MeshDraw) -> bool {
    !draw.pipeline.depth_write
        && !matches!(
            draw.key,
            GeoKey::Morphed(..)
                | GeoKey::Instanced(..)
                | GeoKey::InstancedLod(..)
                | GeoKey::Batched(..)
        )
}

/// Whether anything in `scene` can sway.
fn is_windy(scene: &Scene) -> bool {
    #[cfg(feature = "foliage-wind")]
    {
        scene.wind.strength > 0.0
    }
    #[cfg(not(feature = "foliage-wind"))]
    {
        let _ = scene;
        false
    }
}

/// How an opaque `draw` that is not solid (a cutout, a fading level of detail, foliage) is marked, besides
/// those of its instances that moved. It writes depth, so TAA finds the history of what stands still as
/// it does for a solid mesh. What changes its shape has no motion vectors.
fn opaque_mark(draw: &MeshDraw, windy: bool) -> Option<ReactiveMesh> {
    if !draw.pipeline.depth_write || matches!(draw.key, GeoKey::Morphed(..)) {
        return Some(ReactiveMesh::Marked);
    }
    #[cfg(feature = "foliage-wind")]
    if windy {
        return Some(ReactiveMesh::Swaying);
    }
    let _ = windy;
    None
}

impl Renderer {
    /// Starts motion tracking for a frame rendered through `composer`.
    pub(super) fn begin_motion_frame(&mut self, composer: &EffectComposer, scene_id: u64) {
        let on = composer.config().temporal_active();
        if !on {
            self.motion.reactive_mask.release_attachments();
        }
        self.motion.begin_frame(on);
        self.motion.check_scene(scene_id);
    }

    /// Tells `composer` whether an opaque mesh (regular, LOD, `InstancedMesh`, `BatchedMesh`, or
    /// `SkinnedMesh`) moved this frame and, if one did, stamps the moved meshes' motion into its
    /// `1× Rg16Float` velocity target. `camera` is the jittered camera the scene was drawn with.
    pub(super) fn encode_taa_velocity(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
    ) {
        let (moved, changed) = self.motion.frame_changes(scene);
        let prev_skin_bgl = composer.taa_prev_skin_bgl();
        {
            let mut uploader =
                crate::upload::BufferUploader::from_belt(&mut self.staging_belt, encoder, queue);
            if !composer.prepare_taa_velocity_with(device, &mut uploader, camera, moved, changed) {
                return;
            }
            self.motion
                .upload(device, &mut uploader, prev_skin_bgl.as_ref());
        }
        if composer.taa_velocity_pipeline().is_none() {
            return;
        }
        let w = composer.hdr_target().width() as f32;
        let h = composer.hdr_target().height() as f32;
        let curr_vp = camera.view_proj();
        let prev_vp = composer.taa_prev_view_proj().unwrap_or(curr_vp);
        let motion_rect = self.compute_taa_motion_rect(curr_vp, prev_vp, w, h);
        composer.set_taa_motion_rect(motion_rect);
        if let Some((pipeline, mut prev_pass)) = composer.begin_taa_prev_motion_depth(encoder) {
            self.draw_moved_velocity_batches(pipeline, &mut prev_pass, true);
        }
        let (Some(pipeline), Some(mut pass)) = (
            composer.taa_velocity_pipeline(),
            composer.begin_taa_velocity(encoder),
        ) else {
            return;
        };
        self.draw_moved_velocity_batches(pipeline, &mut pass, false);
    }

    /// Computes a conservative input-pixel bounding rect `[min_x, min_y, max_x, max_y]` covering
    /// the current- and previous-frame silhouettes of all moved velocity-pass instances, padded
    /// for 3×3 dilation and Catmull-Rom filtering. Falls back to `[0, 0, w, h]` whenever any mover
    /// is skinned, unbounded, crosses the near plane, or exceeds a small instance cap.
    fn compute_taa_motion_rect(&self, curr_vp: Mat4, prev_vp: Mat4, w: f32, h: f32) -> [f32; 4] {
        let full = [0.0, 0.0, w, h];
        #[cfg(feature = "skinned")]
        if !self.motion.skinned.moved_draws().is_empty() {
            return full;
        }
        const MAX_PROJECTED_MOVERS: usize = 256;
        const PAD_PX: f32 = 6.0;
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut count = 0usize;

        let mut project_aabb = |mvp: Mat4, lo: Vec3, hi: Vec3| -> bool {
            for corner in 0..8u32 {
                let p = Vec3::new(
                    if corner & 1 == 0 { lo.x } else { hi.x },
                    if corner & 2 == 0 { lo.y } else { hi.y },
                    if corner & 4 == 0 { lo.z } else { hi.z },
                );
                let clip = mvp * p.extend(1.0);
                if clip.w <= 1e-4 || !clip.w.is_finite() {
                    return false;
                }
                let inv_w = 1.0 / clip.w;
                let px = (clip.x * inv_w * 0.5 + 0.5) * w;
                let py = (0.5 - clip.y * inv_w * 0.5) * h;
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
            true
        };

        for draw in &self.opaque_draws {
            let (Some(batch), Some(motion)) = (
                self.batches.get_id(draw.batch_id),
                self.motion.batches.get(&draw.key),
            ) else {
                continue;
            };
            if motion.buffer.is_none() {
                continue;
            }
            let Some(local_aabb) = batch.mesh.local_aabb() else {
                if runs_within(&motion.moved, draw.range.clone())
                    .next()
                    .is_some()
                {
                    return full;
                }
                continue;
            };
            for run in runs_within(&motion.moved, draw.range.clone()) {
                count += (run.end - run.start) as usize;
                if count > MAX_PROJECTED_MOVERS {
                    return full;
                }
                for idx in run {
                    let (Some(curr_inst), Some(prev_inst)) = (
                        batch.instances.get(idx as usize),
                        motion.prev.get(idx as usize),
                    ) else {
                        return full;
                    };
                    let curr_model = TaaPrevInstance::of(curr_inst).model_matrix();
                    let prev_model = prev_inst.model_matrix();
                    if !project_aabb(curr_vp * curr_model, local_aabb.min, local_aabb.max)
                        || !project_aabb(prev_vp * prev_model, local_aabb.min, local_aabb.max)
                    {
                        return full;
                    }
                }
            }
        }

        if count == 0 {
            return [1e9, 1e9, -1e9, -1e9];
        }
        [
            (min_x - PAD_PX).clamp(0.0, w),
            (min_y - PAD_PX).clamp(0.0, h),
            (max_x + PAD_PX).clamp(0.0, w),
            (max_y + PAD_PX).clamp(0.0, h),
        ]
    }

    fn draw_moved_velocity_batches<'a>(
        &'a self,
        pipeline: &'a crate::post::TaaVelocityPipeline,
        pass: &mut wgpu::RenderPass<'a>,
        prev_only: bool,
    ) {
        let defaults = &self.mesh_shared.resources().defaults;
        // Only the instances that moved: static pixels keep the camera's reprojection at 0 cost.
        for draw in &self.opaque_draws {
            let (Some(batch), Some(motion)) = (
                self.batches.get_id(draw.batch_id),
                self.motion.batches.get(&draw.key),
            ) else {
                continue;
            };
            let Some(prev) = motion.buffer.as_ref() else {
                continue;
            };
            if draw.solid {
                for run in runs_within(&motion.moved, draw.range.clone()) {
                    pipeline.draw_instanced(pass, prev_only, &batch.pass, prev, run);
                }
            } else {
                let mat_bg = self
                    .material_bgs
                    .get(draw.tex)
                    .unwrap_or_else(|| defaults.bind_group());
                for run in runs_within(&motion.moved, draw.range.clone()) {
                    pipeline.draw_instanced_cutout(
                        pass,
                        prev_only,
                        &batch.pass,
                        &defaults.layout,
                        mat_bg,
                        prev,
                        run,
                    );
                }
            }
        }
        #[cfg(feature = "skinned")]
        if let Some(skinned_pass) = &self.skinned_pass {
            for moved_skin in self.motion.skinned.moved_draws() {
                let Some((is_dqs, curr_bgl, curr_bg, vb, ib, idx_count)) =
                    skinned_pass.prepared_velocity_draw(moved_skin.draw_index)
                else {
                    continue;
                };
                if is_dqs != moved_skin.is_dqs {
                    continue;
                }
                let Some(prev_bg) = self
                    .motion
                    .skinned
                    .prev_bind_group(moved_skin.is_dqs, moved_skin.prev_pool_slot)
                else {
                    continue;
                };
                pipeline.draw_skinned(
                    pass, prev_only, is_dqs, curr_bgl, curr_bg, prev_bg, vb, ib, idx_count,
                );
            }
        }
    }

    /// Whether the prepared view of `scene` contains any built-in reactive surface (`Water`,
    /// transmissive glass, alpha-blended mesh/sprite/point, or a cutout that moved or may sway).
    pub(super) fn has_builtin_reactive_draws(&self, scene: &Scene) -> bool {
        #[cfg(feature = "water")]
        let has_water = self.offscreen.water.draw_count() > 0;
        #[cfg(not(feature = "water"))]
        let has_water = false;

        has_water
            || !self.transmissive_draws.is_empty()
            || !self.sorted_draws.is_empty()
            || !self.points_draws.is_empty()
            || self.motion.films_left().next().is_some()
            || self.nonsolid_opaque_draws().iter().any(|draw| {
                opaque_mark(draw, is_windy(scene)).is_some()
                    || self.motion.moved_runs(draw).next().is_some()
            })
    }

    /// Prepares uniform and water-instance buffers for stamping built-in reactive surfaces into
    /// `composer`'s `1× R8Unorm` reactive mask.
    pub(super) fn prepare_builtin_reactive_mask(
        &mut self,
        composer: &EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        jittered_camera: &Camera,
    ) -> Option<u32> {
        let hdr = composer.hdr_target();
        let depth_view = hdr.depth_view()?;
        let depth_msaa = hdr.formats().samples > 1;
        let viewport = (hdr.width(), hdr.height());
        let motion = composer.taa_reactive_motion(jittered_camera)?;

        let mut waters = std::mem::take(self.motion.reactive_mask.water_scratch_mut());
        waters.clear();
        #[cfg(feature = "water")]
        for node in self.offscreen.water.drawn_nodes() {
            // One for each, also if it were gone: they are drawn by their place in this list.
            let entry = scene.waters().iter().find(|w| w.node == node);
            let size = entry.map_or(glam::Vec2::ZERO, crate::water::vertex_scale);
            let reactivity = entry.map_or(0.0, |w| w.surface.taa_reactivity.clamp(0.0, 1.0));
            waters.push(WaterReactiveInstance {
                world: self.scene_world_matrix(scene, node).to_cols_array_2d(),
                size_weight: [size.x, size.y, reactivity, 0.0],
            });
        }
        #[cfg(not(feature = "water"))]
        let _ = scene;
        let water_count = waters.len() as u32;
        self.motion.left.clear();
        let left = self.motion.films_left().map(|f| (f.batch, f.instance));
        let (batches, left): (Vec<_>, Vec<_>) = left.unzip();
        self.motion.left = batches;
        {
            let mut uploader =
                crate::upload::BufferUploader::from_belt(&mut self.staging_belt, encoder, queue);
            self.motion.reactive_mask.prepare(
                device,
                &mut uploader,
                jittered_camera,
                viewport,
                (depth_view, depth_msaa),
                &motion,
                #[cfg(feature = "foliage-wind")]
                crate::mesh::wind_wgsl::wind_uniforms(&scene.wind, scene.time),
                &waters,
            );
            let mask = &mut self.motion.reactive_mask;
            mask.prepare_left(device, &mut uploader, &left);
        }
        *self.motion.reactive_mask.water_scratch_mut() = waters;
        Some(water_count)
    }

    /// Marks in last frame's mask, in full, where the prepared films that left were. Returns `false` if
    /// none did.
    pub(super) fn mark_films_left(
        &self,
        composer: &mut EffectComposer,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        depth_msaa: bool,
    ) -> bool {
        if self.motion.left.is_empty() {
            return false;
        }
        let Some(mut pass) = composer.begin_taa_last_reactive_mask(encoder) else {
            return false;
        };
        for (i, &batch) in (0..).zip(&self.motion.left) {
            if let Some(batch) = self.batches.get_id(batch) {
                let mask = &self.motion.reactive_mask;
                mask.draw_left(device, depth_msaa, &mut pass, &batch.pass, i);
            }
        }
        true
    }

    /// Stamps all prepared built-in reactive surfaces into `pass` (`relic-taa-reactive-pass`).
    pub(super) fn draw_builtin_reactive_mask<'a>(
        &'a self,
        scene: &Scene,
        device: &wgpu::Device,
        depth_msaa: bool,
        water_count: u32,
        pass: &mut wgpu::RenderPass<'a>,
    ) -> bool {
        let mask = &self.motion.reactive_mask;
        let marked = ReactiveMesh::Marked;
        let mut drew = false;
        #[cfg(feature = "water")]
        if water_count > 0 {
            let surfaces = self.offscreen.water.drawn_vertices();
            mask.draw_waters(device, depth_msaa, pass, (0..water_count).zip(surfaces));
            drew = true;
        }
        #[cfg(not(feature = "water"))]
        let _ = water_count;
        for draw in &self.transmissive_draws {
            if let TransmissiveDraw::Mesh(mesh) = draw
                && let Some(batch) = self.batches.get_id(mesh.batch_id)
            {
                let range = mesh.range.clone();
                mask.draw_meshes(device, depth_msaa, marked, pass, &batch.pass, range);
                drew = true;
            }
        }
        for draw in &self.sorted_draws {
            match draw {
                SortedDraw::Mesh(mesh) => {
                    let Some(batch) = self.batches.get_id(mesh.batch_id) else {
                        continue;
                    };
                    let mut draw = |which, range| {
                        mask.draw_meshes(device, depth_msaa, which, pass, &batch.pass, range);
                    };
                    if is_film(mesh) {
                        draw(ReactiveMesh::Film, mesh.range.clone());
                        if let Some(slots) = self.motion.restless.get(&mesh.batch_id) {
                            runs_within(slots, mesh.range.clone())
                                .for_each(|run| draw(marked, run));
                        }
                    } else {
                        draw(marked, mesh.range.clone());
                    }
                    drew = true;
                }
                SortedDraw::Sprite(sprite) => {
                    if let Some(sprites) = &self.sprites {
                        let (qvb, qib, ivb, count) = sprites.reactive_buffers();
                        let end = sprite.range.end.min(count);
                        let start = sprite.range.start.min(end);
                        if start < end {
                            mask.draw_sprites(device, depth_msaa, pass, qvb, qib, ivb, start..end);
                            drew = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(points) = &self.points {
            let (dvb, ivb, count) = points.reactive_buffers();
            for draw in &self.points_draws {
                let end = draw.range.end.min(count);
                let start = draw.range.start.min(end);
                if start < end {
                    mask.draw_points(device, depth_msaa, pass, dvb, ivb, start..end);
                    drew = true;
                }
            }
        }
        let windy = is_windy(scene);
        for draw in self.nonsolid_opaque_draws() {
            let Some(batch) = self.batches.get_id(draw.batch_id) else {
                continue;
            };
            let mut stamp = |which, range| {
                mask.draw_meshes(device, depth_msaa, which, pass, &batch.pass, range);
                drew = true;
            };
            let whole = opaque_mark(draw, windy);
            if let Some(which) = whole {
                stamp(which, draw.range.clone());
            }
            if whole != Some(marked) {
                self.motion
                    .moved_runs(draw)
                    .for_each(|run| stamp(marked, run));
            }
        }
        drew
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instance_at(x: f32) -> InstanceData {
        InstanceData::new(
            glam::Vec3::new(x, 0.0, 0.0),
            glam::Vec3::ONE,
            glam::Quat::IDENTITY,
            [1.0; 3],
        )
    }

    #[test]
    fn records_previous_placements_only_while_enabled_and_flags_motion() {
        let node = relic_core::SceneGraph::new().add_root("node", relic_core::Transform::default());
        let key = GeoKey::Box;
        let mut motion = MotionHistory::default();
        motion.begin_frame(false);
        motion.begin_view();
        motion.record(key, 0, node, &instance_at(1.0));
        assert!(
            motion.cur.is_empty() && motion.batches.is_empty(),
            "off is free"
        );

        motion.begin_frame(true);
        motion.begin_view();
        motion.record(key, 2, node, &instance_at(1.0));
        assert!(!motion.moved, "a new node has no motion");
        assert!(
            !motion.batches.contains_key(&key),
            "static batches skip per-instance BatchMotion allocation"
        );

        motion.begin_frame(true);
        motion.begin_view();
        motion.record(key, 0, node, &instance_at(1.5));
        assert!(motion.moved);
        assert_eq!(
            motion.batches[&key].prev[0],
            TaaPrevInstance::of(&instance_at(1.0))
        );

        motion.begin_frame(true);
        motion.begin_view();
        motion.record(key, 0, node, &instance_at(1.5));
        assert!(!motion.moved, "a node that stopped has no motion");

        motion.begin_frame(false);
        assert!(motion.prev.is_empty() && motion.batches.is_empty());
    }

    #[test]
    fn only_moved_instances_are_redrawn_and_only_their_placement_is_motion() {
        let mut graph = relic_core::SceneGraph::new();
        let nodes: Vec<_> = (0..5)
            .map(|i| graph.add_root(format!("n{i}"), relic_core::Transform::default()))
            .collect();
        let key = GeoKey::Box;
        let here = &relic_core::Scene::new();
        let mut motion = MotionHistory::default();
        motion.begin_frame(true);
        motion.begin_view();
        for (i, &node) in nodes.iter().enumerate() {
            motion.record(key, i as u32, node, &instance_at(i as f32));
        }
        assert_eq!(motion.frame_changes(here), (false, false), "first sight");

        motion.begin_frame(true);
        motion.begin_view();
        for (i, &node) in nodes.iter().enumerate() {
            let x = if i == 1 || i == 2 || i == 4 {
                9.0
            } else {
                i as f32
            };
            let mut instance = instance_at(x);
            if i == 3 {
                instance.color_metallic[0] = 0.25;
            }
            motion.record(key, i as u32, node, &instance);
        }
        assert_eq!(
            motion.frame_changes(here),
            (true, false),
            "a recolour is left to the content watch"
        );
        assert_eq!(motion.batches[&key].moved, [1, 2, 4]);
        let runs: Vec<_> = runs_within(&motion.batches[&key].moved, 0..5).collect();
        assert_eq!(runs, [1..3, 4..5], "one draw per run of moved instances");
        let runs: Vec<_> = runs_within(&motion.batches[&key].moved, 2..4).collect();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0], 2..3, "clipped to the draw's range");
    }

    #[test]
    fn an_updated_instanced_mesh_is_a_change_only_while_enabled() {
        let mut motion = MotionHistory::default();
        let here = &relic_core::Scene::new();
        motion.note_change();
        assert_eq!(motion.frame_changes(here), (false, false));
        motion.begin_frame(true);
        motion.note_change();
        assert_eq!(motion.frame_changes(here), (false, true));
        motion.begin_frame(true);
        assert_eq!(
            motion.frame_changes(here),
            (false, false),
            "cleared each frame"
        );
    }

    #[test]
    fn nothing_is_compared_while_taa_is_off() {
        let scene = relic_core::Scene::new();
        let mut motion = MotionHistory::default();
        motion.begin_frame(false);
        assert_eq!(motion.frame_changes(&scene), (false, false));
        assert_eq!(
            motion.content.observed(),
            0,
            "off: the scene is not compared"
        );
        motion.begin_frame(true);
        motion.frame_changes(&scene);
        assert_eq!(motion.content.observed(), 1, "on: once per frame");
        motion.begin_frame(false);
        assert_eq!(motion.content.observed(), 0, "turning off frees the copy");
    }
}
