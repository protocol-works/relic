//! [`Water`] surfaces of a [`Scene`].

use super::{Group, Scene};
use crate::scene::NodeId;
#[cfg(feature = "water-ripples")]
use crate::water::WaterRippleImpulse;
use crate::water::{Water, WaterEntry};

/// Maximum number of recent [`WaterRippleImpulse`] events retained in a [`Scene`]'s queue.
#[cfg(feature = "water-ripples")]
const MAX_QUEUED_WATER_RIPPLES: usize = 64;

impl Scene {
    /// Adds a root [`Water`] surface and returns its [`NodeId`].
    pub fn add_water(&mut self, water: Water) -> NodeId {
        self.push_water(None, water)
    }

    /// Adds a [`Water`] surface as a child of `parent` and returns its [`NodeId`].
    pub fn add_water_to(&mut self, parent: Group, water: Water) -> NodeId {
        self.push_water(Some(parent), water)
    }

    fn push_water(&mut self, parent: Option<Group>, water: Water) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, water.name, water.transform),
            None => self.graph.add_root(water.name, water.transform),
        };
        self.offscreen.waters.push(WaterEntry {
            node,
            size: water.size,
            course: water.course,
            surface: water.surface,
        });
        node
    }

    /// Registered water surfaces.
    pub fn waters(&self) -> &[WaterEntry] {
        &self.offscreen.waters
    }

    /// Mutable access to the [`WaterEntry`] attached to `id`.
    pub fn water_mut(&mut self, id: NodeId) -> Option<&mut WaterEntry> {
        self.offscreen.waters.iter_mut().find(|w| w.node == id)
    }

    /// Enqueues a [`WaterRippleImpulse`] at the current [`Scene::time`] for every water surface
    /// with [`crate::WaterSurface::ripples_sim`] enabled.
    #[cfg(feature = "water-ripples")]
    pub fn push_water_ripple(&mut self, impulse: WaterRippleImpulse) {
        self.offscreen.next_water_ripple_seq =
            self.offscreen.next_water_ripple_seq.saturating_add(1);
        let seq = self.offscreen.next_water_ripple_seq;
        let t = if self.time.is_finite() {
            self.time
        } else {
            0.0
        };
        if self.offscreen.water_ripples.len() >= MAX_QUEUED_WATER_RIPPLES {
            let excess = self.offscreen.water_ripples.len() + 1 - MAX_QUEUED_WATER_RIPPLES;
            self.offscreen.water_ripples.drain(0..excess);
        }
        self.offscreen.water_ripples.push((seq, t, impulse));
    }

    /// Queued `(sequence, scene_time, impulse)` water ripple impulses.
    #[cfg(feature = "water-ripples")]
    pub fn water_ripples(&self) -> &[(u64, f32, WaterRippleImpulse)] {
        &self.offscreen.water_ripples
    }

    /// Water ripple impulses enqueued strictly after sequence `last_seq`.
    #[cfg(feature = "water-ripples")]
    pub fn water_ripples_since(
        &self,
        last_seq: u64,
    ) -> impl Iterator<Item = (u64, f32, WaterRippleImpulse)> + '_ {
        self.offscreen
            .water_ripples
            .iter()
            .copied()
            .filter(move |(seq, _, _)| *seq > last_seq)
    }

    /// Latest monotonic sequence number assigned to a water ripple impulse (`0` when none pushed).
    #[cfg(feature = "water-ripples")]
    pub fn water_ripple_seq(&self) -> u64 {
        self.offscreen.next_water_ripple_seq
    }

    /// Clears queued water ripple impulses.
    #[cfg(feature = "water-ripples")]
    pub fn clear_water_ripples(&mut self) {
        self.offscreen.water_ripples.clear();
    }
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3};

    use super::*;
    use crate::scene::Transform;
    use crate::water::WaterSurface;

    #[test]
    fn waters_follow_their_node_and_leave_with_it() {
        let mut scene = Scene::new();
        let group = scene.add_group("valley", Transform::from_xyz(0.0, -1.0, 0.0));
        let lake = scene.add_water_to(
            group,
            Water::new(8.0, 4.0).with_position(Vec3::new(2.0, 0.0, 0.0)),
        );
        assert_eq!(scene.world_position(lake), Vec3::new(2.0, -1.0, 0.0));
        assert_eq!(scene.waters().len(), 1);
        assert_eq!(scene.waters()[0].size, Vec2::new(8.0, 4.0));
        if let Some(entry) = scene.water_mut(lake) {
            entry.surface = WaterSurface::stream(Vec2::X);
        }
        assert_eq!(scene.waters()[0].surface.flow, Vec2::X);

        assert!(scene.remove_node(group));
        assert!(scene.waters().is_empty());
        let pond = scene.add_water(Water::new(1.0, 1.0));
        scene.clear();
        assert!(scene.waters().is_empty());
        assert!(scene.water_mut(pond).is_none());
    }

    #[cfg(feature = "water-ripples")]
    #[test]
    fn water_ripple_impulses_queue_monotonically_and_bound_capacity() {
        let mut scene = Scene::new();
        assert_eq!(scene.water_ripple_seq(), 0);
        assert!(scene.water_ripples().is_empty());

        scene.time = 0.5;
        scene.push_water_ripple(WaterRippleImpulse::new([1.0, -0.5], 0.3, -0.6));
        assert_eq!(scene.water_ripple_seq(), 1);
        let since0: Vec<_> = scene.water_ripples_since(0).collect();
        assert_eq!(since0.len(), 1);
        assert_eq!(since0[0].0, 1);
        assert_eq!(since0[0].1, 0.5);
        assert_eq!(since0[0].2.world_xz, [1.0, -0.5]);
        assert_eq!(scene.water_ripples_since(1).count(), 0);

        for i in 0..80 {
            scene.time = 1.0 + i as f32 * 0.01;
            scene.push_water_ripple(WaterRippleImpulse::new([i as f32, 0.0], 0.25, 0.4));
        }
        assert_eq!(scene.water_ripples().len(), MAX_QUEUED_WATER_RIPPLES);
        assert_eq!(scene.water_ripple_seq(), 81);
        assert_eq!(scene.water_ripples()[0].0, 18);

        scene.clear_water_ripples();
        assert!(scene.water_ripples().is_empty());
        scene.clear();
        assert_eq!(scene.water_ripple_seq(), 0);
    }
}
