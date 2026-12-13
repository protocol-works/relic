//! [`Water`] surfaces of a [`Scene`].

use super::{Group, Scene};
use crate::scene::NodeId;
use crate::water::{Water, WaterEntry};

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
}
