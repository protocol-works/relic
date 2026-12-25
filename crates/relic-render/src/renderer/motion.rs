//! Previous-frame placements of opaque instanced meshes for the temporal anti-aliasing velocity
//! prepass, and the prepass itself.
//!
//! While TAA is on, every opaque mesh drawn in the main view records where its node was last
//! frame. When any of them moved, the previous placements are uploaded beside each batch's
//! instance buffer and the instances that moved are redrawn into the composer's velocity target.
//! Every edit of the scene, placements included, is also a content change
//! ([`ContentWatch`](super::taa_signature::ContentWatch)): motion vectors keep moving meshes
//! sharp, but their shadows, reflections and what they uncover are not reprojected, so
//! accumulation starts over once the scene holds still. Nothing is recorded, compared or
//! allocated while TAA is off.

use std::ops::Range;

use relic_core::{Camera, NodeId};

use super::taa_signature::ContentWatch;

use super::Renderer;
use super::geo_key::GeoKey;
use crate::mesh::InstanceData;
use crate::post::{EffectComposer, TaaPrevInstance};

/// Previous placements of one batch, indexed like its instance buffer.
#[derive(Debug, Default)]
struct BatchMotion {
    prev: Vec<TaaPrevInstance>,
    /// Instance indices that moved this frame, ascending.
    moved: Vec<u32>,
    buffer: Option<wgpu::Buffer>,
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

/// Whether two instances are placed differently. Only the placement counts: the content
/// signature sees every other edit, including what the fourth position and scale lanes pack.
#[inline]
fn placed_differently(a: &TaaPrevInstance, b: &TaaPrevInstance) -> bool {
    let a: &[f32; 12] = bytemuck::cast_ref(a);
    let b: &[f32; 12] = bytemuck::cast_ref(b);
    let mut diff = 0;
    for lane in 0..12 {
        // Adding zero turns -0.0 into 0.0 and changes nothing else.
        let lanes = (a[lane] + 0.0).to_bits() ^ (b[lane] + 0.0).to_bits();
        diff |= if lane == 3 || lane == 7 { 0 } else { lanes };
    }
    diff != 0
}

/// Per-node instances of the last two frames and the per-batch upload buffers.
#[derive(Debug, Default)]
pub(super) struct MotionHistory {
    enabled: bool,
    /// Stamp of entries valid in `prev`.
    prev_stamp: u64,
    /// Stamp of entries valid in `cur`.
    cur_stamp: u64,
    /// Next monotonic non-zero stamp.
    next_stamp: u64,
    /// Placements drawn last frame, densely indexed by `NodeId::index()`.
    prev: Vec<RecordedPlacement>,
    /// Placements drawn this frame, densely indexed by `NodeId::index()`.
    cur: Vec<RecordedPlacement>,
    batches: super::FastHashMap<GeoKey, BatchMotion>,
    /// Batch keys that recorded at least one moved instance in the current view.
    dirty_batches: Vec<GeoKey>,
    /// Whether any mesh drawn this view moved since the last frame.
    moved: bool,
    /// Whether an `InstancedMesh` or `BatchedMesh` was rewritten this frame.
    changed: bool,
    /// The scene as last frame left it, to compare with this frame.
    content: ContentWatch,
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
    /// everything.
    pub(super) fn begin_frame(&mut self, enabled: bool) {
        if !enabled {
            if self.enabled {
                *self = Self::default();
            }
            return;
        }
        self.enabled = true;
        self.changed = false;
        self.prev_stamp = self.cur_stamp;
        std::mem::swap(&mut self.prev, &mut self.cur);
        self.bump_cur_stamp();
    }

    /// Starts one view of the frame. Offscreen views are drawn before the main view, so what the
    /// last view recorded is what the main view drew.
    pub(super) fn begin_view(&mut self) {
        if !self.enabled {
            return;
        }
        self.bump_cur_stamp();
        self.moved = false;
        for key in self.dirty_batches.drain(..) {
            if let Some(batch) = self.batches.get_mut(&key) {
                batch.prev.clear();
                batch.moved.clear();
                batch.used = false;
            }
        }
    }

    /// Names the placements recorded in the current view, for [`Self::carry_view`]: `Some(None)`
    /// while TAA is off, and `None` if a mesh moved, because the next view must record it again.
    pub(super) fn still_view(&self) -> Option<Option<u64>> {
        (!(self.enabled && self.moved)).then_some(self.enabled.then_some(self.cur_stamp))
    }

    /// Lets the placements of view `stamp` stand for the current view, instead of recording equal
    /// ones again: nothing may be recorded in the current view before or after. Works only if
    /// `stamp` was the last frame's view; otherwise returns `false` and changes nothing.
    pub(super) fn carry_view(&mut self, stamp: Option<u64>) -> bool {
        if !self.enabled {
            return true;
        }
        if stamp != Some(self.prev_stamp) {
            return false;
        }
        std::mem::swap(&mut self.prev, &mut self.cur);
        self.cur_stamp = self.prev_stamp;
        // The placements before those are gone. No view has stamp zero.
        self.prev_stamp = 0;
        true
    }

    /// Notes a change that motion vectors do not carry, such as an updated `InstancedMesh`.
    pub(super) fn note_change(&mut self) {
        self.changed |= self.enabled;
    }

    /// Whether this frame moved a mesh the main view draws, and whether `scene` changed since
    /// the last frame. Call it once per frame, after the main view. Does nothing while TAA is off.
    fn frame_changes(&mut self, scene: &relic_core::Scene) -> (bool, bool) {
        if !self.enabled {
            return (false, false);
        }
        let content = self.content.observe(scene);
        (self.moved, self.changed || content)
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
        self.moved |= moved;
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
            let batch = self.batches.entry(key).or_default();
            if !batch.used {
                batch.used = true;
                self.dirty_batches.push(key);
            }
            let index = index as usize;
            if batch.prev.len() <= index {
                batch.prev.resize(index + 1, cur_inst);
            }
            batch.prev[index] = prev;
            batch.moved.push(index as u32);
        }
    }

    /// Whether any opaque instanced mesh moved since the previous frame.
    #[cfg(feature = "xr")]
    #[inline]
    pub(super) const fn has_moved(&self) -> bool {
        self.enabled && self.moved
    }

    /// Uploads recorded previous-frame transforms for moved batches directly via `queue`.
    #[cfg(feature = "xr")]
    pub(super) fn upload_with_queue(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut uploader = crate::upload::BufferUploader::from_queue(queue);
        self.upload(device, &mut uploader);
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

    /// Uploads the recorded placements of batches with motion, bounding idle buffer retention.
    fn upload(&mut self, device: &wgpu::Device, uploader: &mut crate::upload::BufferUploader<'_>) {
        if self.batches.len() > 64 {
            self.batches.retain(|_, b| b.used);
        }
        for key in &self.dirty_batches {
            let Some(batch) = self.batches.get_mut(key) else {
                continue;
            };
            if batch.moved.is_empty() {
                continue;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&batch.prev);
            let fits = batch
                .buffer
                .as_ref()
                .is_some_and(|b| b.size() >= bytes.len() as u64);
            if !fits {
                batch.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("relic-taa-prev-instances"),
                    size: (bytes.len() as u64).next_power_of_two().max(256),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            if let Some(buffer) = &batch.buffer {
                uploader.write_buffer(buffer, 0, bytes);
            }
        }
    }
}

impl Renderer {
    /// Starts motion tracking for a frame rendered through `composer`.
    pub(super) fn begin_motion_frame(&mut self, composer: &EffectComposer) {
        self.motion.begin_frame(composer.config().taa.enabled);
    }

    /// Tells `composer` whether an opaque instanced mesh moved this frame and, if one did, stamps
    /// the moved meshes' motion into its velocity target. `camera` is the jittered camera the
    /// scene was drawn with.
    pub(super) fn encode_taa_velocity(
        &mut self,
        composer: &mut EffectComposer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &relic_core::Scene,
        camera: &Camera,
    ) {
        let (moved, changed) = self.motion.frame_changes(scene);
        {
            let mut uploader =
                crate::upload::BufferUploader::from_belt(&mut self.staging_belt, encoder, queue);
            if !composer.prepare_taa_velocity_with(device, &mut uploader, camera, moved, changed) {
                return;
            }
            self.motion.upload(device, &mut uploader);
        }
        let Some(pipeline) = composer.taa_velocity_pipeline() else {
            return;
        };
        let Some(mut pass) = composer.begin_taa_velocity(encoder) else {
            return;
        };
        // Only the instances that moved: the rest keep the camera's motion.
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
            for run in runs_within(&motion.moved, draw.range.clone()) {
                pipeline.draw_instanced(&mut pass, &batch.pass, prev, run);
            }
        }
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
