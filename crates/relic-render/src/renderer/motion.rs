//! Previous-frame placements of opaque instanced meshes for the temporal anti-aliasing velocity
//! prepass, and the prepass itself.
//!
//! While TAA is on, every opaque instanced mesh drawn in the main view records where its node was
//! last frame. When any of them moved, the previous placements are uploaded beside each batch's
//! instance buffer and the instances that moved are redrawn into the composer's velocity target.
//! A mesh whose material changed, a mesh added or removed, and an updated `InstancedMesh` or
//! `BatchedMesh` are reported as content changes instead, which motion vectors do not carry.
//! Nothing is recorded or allocated while TAA is off.

use std::collections::HashMap;
use std::ops::Range;

use relic_core::{Camera, NodeId};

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

/// Per-node instances of the last two frames and the per-batch upload buffers.
#[derive(Debug, Default)]
pub(super) struct MotionHistory {
    enabled: bool,
    /// Instances drawn last frame, by node.
    prev: HashMap<NodeId, InstanceData>,
    /// Instances drawn this frame, by node.
    cur: HashMap<NodeId, InstanceData>,
    batches: HashMap<GeoKey, BatchMotion>,
    /// Whether any mesh drawn this view moved since the last frame.
    moved: bool,
    /// Whether anything changed this frame that motion vectors do not carry.
    changed: bool,
}

/// Runs of consecutive indices in `sorted` that fall inside `range`.
fn runs_within(sorted: &[u32], range: Range<u32>) -> impl Iterator<Item = Range<u32>> + '_ {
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
        std::mem::swap(&mut self.prev, &mut self.cur);
        self.cur.clear();
    }

    /// Starts one view of the frame. Offscreen views are drawn before the main view, so what the
    /// last view recorded is what the main view drew.
    pub(super) fn begin_view(&mut self) {
        if !self.enabled {
            return;
        }
        self.cur.clear();
        self.moved = false;
        for batch in self.batches.values_mut() {
            batch.prev.clear();
            batch.moved.clear();
            batch.used = false;
        }
    }

    /// Notes a change that motion vectors do not carry, such as an updated `InstancedMesh`.
    pub(super) fn note_change(&mut self) {
        self.changed |= self.enabled;
    }

    /// Whether this frame moved a mesh, and whether it changed content in another way.
    fn frame_changes(&self) -> (bool, bool) {
        if !self.enabled {
            return (false, false);
        }
        // A mesh appeared or disappeared, unless this is the first frame.
        let added_or_removed = !self.prev.is_empty() && self.cur.len() != self.prev.len();
        (self.moved, self.changed || added_or_removed)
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
        let cur = TaaPrevInstance::of(instance);
        let (prev, moved) = match self.prev.get(&node) {
            Some(last) => {
                // Last frame's instance moved to this frame's placement: it differs from last
                // frame only if the mesh moved, and from this frame only if anything else (a
                // material, emissive or fog edit) changed.
                let [x, y, z, _] = instance.pos_emissive;
                let [sx, sy, sz, _] = instance.scale_fog;
                let placed_here = InstanceData {
                    pos_emissive: [x, y, z, last.pos_emissive[3]],
                    scale_fog: [sx, sy, sz, last.scale_fog[3]],
                    rotation: instance.rotation,
                    ..*last
                };
                self.changed |= placed_here != *instance;
                (TaaPrevInstance::of(last), placed_here != *last)
            }
            None => {
                self.changed |= !self.prev.is_empty();
                (cur, false)
            }
        };
        self.moved |= moved;
        self.cur.insert(node, *instance);
        let batch = self.batches.entry(key).or_default();
        let index = index as usize;
        if batch.prev.len() <= index {
            batch.prev.resize(index + 1, cur);
        }
        batch.prev[index] = prev;
        if moved {
            batch.moved.push(index as u32);
        }
        batch.used = true;
    }

    /// Uploads the recorded placements of batches with motion, dropping batches that drew
    /// nothing this frame.
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.batches.retain(|_, b| b.used);
        for batch in self.batches.values_mut().filter(|b| !b.moved.is_empty()) {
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
                queue.write_buffer(buffer, 0, bytes);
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
        camera: &Camera,
    ) {
        let (moved, changed) = self.motion.frame_changes();
        if !composer.prepare_taa_velocity(device, queue, camera, moved, changed) {
            return;
        }
        self.motion.upload(device, queue);
        let Some(pipeline) = composer.taa_velocity_pipeline() else {
            return;
        };
        let Some(mut pass) = composer.begin_taa_velocity(encoder) else {
            return;
        };
        // Only the instances that moved: the rest keep the camera's motion.
        for draw in &self.opaque_draws {
            let (Some(batch), Some(motion)) = (
                self.batches.get(&draw.key),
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
        let batch = &motion.batches[&key];
        assert_eq!(batch.prev.len(), 3);
        assert_eq!(batch.prev[2], TaaPrevInstance::of(&instance_at(1.0)));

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
    fn only_moved_instances_are_redrawn_and_material_edits_are_changes_not_motion() {
        let mut graph = relic_core::SceneGraph::new();
        let nodes: Vec<_> = (0..5)
            .map(|i| graph.add_root(format!("n{i}"), relic_core::Transform::default()))
            .collect();
        let key = GeoKey::Box;
        let mut motion = MotionHistory::default();
        motion.begin_frame(true);
        motion.begin_view();
        for (i, &node) in nodes.iter().enumerate() {
            motion.record(key, i as u32, node, &instance_at(i as f32));
        }
        assert_eq!(motion.frame_changes(), (false, false), "first sight");

        motion.begin_frame(true);
        motion.begin_view();
        for (i, &node) in nodes.iter().enumerate() {
            let x = if i == 1 || i == 2 || i == 4 {
                9.0
            } else {
                i as f32
            };
            motion.record(key, i as u32, node, &instance_at(x));
        }
        assert_eq!(motion.frame_changes(), (true, false));
        assert_eq!(motion.batches[&key].moved, [1, 2, 4]);
        let runs: Vec<_> = runs_within(&motion.batches[&key].moved, 0..5).collect();
        assert_eq!(runs, [1..3, 4..5], "one draw per run of moved instances");
        let runs: Vec<_> = runs_within(&motion.batches[&key].moved, 2..4).collect();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0], 2..3, "clipped to the draw's range");

        // Same places, new colour: a change, no motion.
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
        assert_eq!(motion.frame_changes(), (false, true));

        // A mesh gone is a change too.
        motion.begin_frame(true);
        motion.begin_view();
        motion.record(key, 0, nodes[0], &instance_at(0.0));
        assert_eq!(motion.frame_changes(), (false, true));
    }

    #[test]
    fn an_updated_instanced_mesh_is_a_change_only_while_enabled() {
        let mut motion = MotionHistory::default();
        motion.note_change();
        assert_eq!(motion.frame_changes(), (false, false));
        motion.begin_frame(true);
        motion.note_change();
        assert_eq!(motion.frame_changes(), (false, true));
        motion.begin_frame(true);
        assert_eq!(motion.frame_changes(), (false, false), "cleared each frame");
    }
}
