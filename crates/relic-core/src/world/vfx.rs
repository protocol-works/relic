//! Curve-driven [`VfxEmitter`] attachments of a [`Scene`].

use glam::Mat4;

use super::{Group, Scene};
use crate::scene::NodeId;
use crate::vfx::{VfxEmitter, VfxEmitterEntry};

impl Scene {
    /// Adds a root [`VfxEmitter`] and returns its [`NodeId`].
    ///
    /// Incurs zero rendering or simulation cost while empty.
    pub fn add_vfx_emitter(&mut self, emitter: VfxEmitter) -> NodeId {
        self.push_vfx_emitter(None, emitter)
    }

    /// Adds a [`VfxEmitter`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_vfx_emitter_to(&mut self, parent: Group, emitter: VfxEmitter) -> NodeId {
        self.push_vfx_emitter(Some(parent), emitter)
    }

    fn push_vfx_emitter(&mut self, parent: Option<Group>, emitter: VfxEmitter) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, &emitter.name, emitter.transform),
            None => self.graph.add_root(&emitter.name, emitter.transform),
        };
        if !emitter.visible {
            let _ = self.graph.set_visible(node, false);
        }
        self.vfx_emitters.push(VfxEmitterEntry { node, emitter });
        node
    }

    /// Registered [`VfxEmitterEntry`] records on this scene.
    #[inline]
    pub fn vfx_emitters(&self) -> &[VfxEmitterEntry] {
        &self.vfx_emitters
    }

    /// Looks up the [`VfxEmitter`] attached to `id`.
    pub fn vfx_emitter(&self, id: NodeId) -> Option<&VfxEmitter> {
        self.vfx_emitters
            .iter()
            .find(|e| e.node == id)
            .map(|e| &e.emitter)
    }

    /// Mutable access to the [`VfxEmitter`] attached to `id`.
    pub fn vfx_emitter_mut(&mut self, id: NodeId) -> Option<&mut VfxEmitter> {
        self.vfx_emitters
            .iter_mut()
            .find(|e| e.node == id)
            .map(|e| &mut e.emitter)
    }

    /// Removes all [`VfxEmitterEntry`] attachments while preserving vector capacity.
    pub fn clear_vfx_emitters(&mut self) {
        self.vfx_emitters.clear();
    }

    /// Steps every visible [`VfxEmitter`] attached to this scene by `dt` seconds, using each
    /// node's composed world matrix when [`crate::vfx::VfxConfig::world_space`] is `true`.
    pub fn step_vfx(&mut self, dt: f32) {
        if self.vfx_emitters.is_empty() || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let _ = self.graph.world_matrices_slice();
        let _ = self.graph.world_visibility_slice();
        for entry in &mut self.vfx_emitters {
            if !self.graph.world_visible(entry.node) {
                continue;
            }
            let world = self
                .graph
                .world_matrices_slice()
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            entry.emitter.step_in_world(dt, world);
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::scene::Transform;
    use crate::vfx::VfxConfig;

    #[test]
    fn vfx_emitters_attach_step_follow_visibility_and_remove_cleanly() {
        let mut scene = Scene::new();
        assert!(scene.vfx_emitters().is_empty());
        scene.step_vfx(1.0 / 60.0);

        let group = scene.add_group("torch", Transform::from_xyz(2.0, 3.0, -1.0));
        let id = scene.add_vfx_emitter_to(
            group,
            VfxEmitter::new(VfxConfig::sparks().with_burst_count(12)).with_xyz(0.0, 0.5, 0.0),
        );

        scene.step_vfx(1.0 / 60.0);
        let em = scene.vfx_emitter(id).expect("attached emitter");
        assert!(em.active_count() >= 12);
        assert!(em.is_simulated_in_world());
        let bounds = em
            .world_bounds(scene.world_matrix(id))
            .expect("live bounds");
        assert!(bounds.center().distance(Vec3::new(2.0, 3.5, -1.0)) < 1.0);

        assert!(scene.remove_node(group));
        assert!(scene.vfx_emitters().is_empty());
        assert!(scene.vfx_emitter(id).is_none());
    }
}
