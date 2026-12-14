//! Previous-frame placements of opaque instanced meshes for the temporal anti-aliasing velocity
//! prepass, and the prepass itself.
//!
//! While TAA is on, every opaque instanced mesh drawn in the main view records where its node was
//! last frame. When any of them moved, the moved placements are uploaded beside each batch's
//! instance buffer and the batch is redrawn into the composer's velocity target. Nothing is
//! recorded or allocated while TAA is off.

use std::collections::HashMap;

use relic_core::{Camera, NodeId};

use super::Renderer;
use super::geo_key::GeoKey;
use crate::mesh::InstanceData;
use crate::post::{EffectComposer, TaaPrevInstance};

/// Previous placements of one batch, indexed like its instance buffer.
#[derive(Debug, Default)]
struct BatchMotion {
    prev: Vec<TaaPrevInstance>,
    buffer: Option<wgpu::Buffer>,
    used: bool,
}

/// Per-node placements of the last two frames and the per-batch upload buffers.
#[derive(Debug, Default)]
pub(super) struct MotionHistory {
    enabled: bool,
    /// Placements drawn last frame, by node.
    prev: HashMap<NodeId, TaaPrevInstance>,
    /// Placements drawn this frame, by node.
    cur: HashMap<NodeId, TaaPrevInstance>,
    batches: HashMap<GeoKey, BatchMotion>,
    /// Whether any mesh drawn this frame moved since the last one.
    moved: bool,
}

impl MotionHistory {
    /// Starts a frame: this frame's placements become the previous ones. Turning TAA off frees
    /// everything.
    pub(super) fn begin_frame(&mut self, enabled: bool) {
        if !enabled {
            if self.enabled {
                *self = Self::default();
            }
            return;
        }
        self.enabled = true;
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
            batch.used = false;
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
        let cur = TaaPrevInstance::of(instance);
        let prev = self.prev.get(&node).copied().unwrap_or(cur);
        self.moved |= prev != cur;
        self.cur.insert(node, cur);
        let batch = self.batches.entry(key).or_default();
        let index = index as usize;
        if batch.prev.len() <= index {
            batch.prev.resize(index + 1, cur);
        }
        batch.prev[index] = prev;
        batch.used = true;
    }

    /// Uploads the recorded placements, dropping batches that drew nothing this frame.
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.batches.retain(|_, b| b.used);
        for batch in self.batches.values_mut() {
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
        let moved = self.motion.enabled && self.motion.moved;
        if !composer.prepare_taa_velocity(device, queue, camera, moved) {
            return;
        }
        self.motion.upload(device, queue);
        let Some(pipeline) = composer.taa_velocity_pipeline() else {
            return;
        };
        let Some(mut pass) = composer.begin_taa_velocity(encoder) else {
            return;
        };
        for draw in &self.opaque_draws {
            if let (Some(batch), Some(prev)) = (
                self.batches.get(&draw.key),
                self.motion
                    .batches
                    .get(&draw.key)
                    .and_then(|b| b.buffer.as_ref()),
            ) {
                pipeline.draw_instanced(&mut pass, &batch.pass, prev, draw.range.clone());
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
}
