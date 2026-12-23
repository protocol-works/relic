//! Projected [`Decal`] volumes of a [`Scene`].

use super::{Group, Scene};
use crate::decal::{Decal, DecalEntry};
use crate::scene::NodeId;

impl Scene {
    /// Adds a root projected [`Decal`] volume and returns its [`NodeId`].
    pub fn add_decal(&mut self, decal: Decal) -> NodeId {
        self.push_decal(None, decal)
    }

    /// Adds a projected [`Decal`] volume as a child of `parent` and returns its [`NodeId`].
    pub fn add_decal_to(&mut self, parent: Group, decal: Decal) -> NodeId {
        self.push_decal(Some(parent), decal)
    }

    fn push_decal(&mut self, parent: Option<Group>, decal: Decal) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, decal.name, decal.transform),
            None => self.graph.add_root(decal.name, decal.transform),
        };
        if !decal.visible {
            let _ = self.graph.set_visible(node, false);
        }
        self.decals.push(DecalEntry {
            node,
            albedo_map: decal.albedo_map,
            color: decal.color,
            opacity: decal.opacity,
            roughness: decal.roughness,
            wetness: decal.wetness,
            normal_fade: decal.normal_fade,
            mode: decal.mode,
            porosity: decal.porosity,
            stain_opacity: decal.stain_opacity,
            normal_map: decal.normal_map,
            normal_scale: decal.normal_scale,
        });
        node
    }

    /// Registered projected decal volumes.
    pub fn decals(&self) -> &[DecalEntry] {
        &self.decals
    }

    /// Mutable access to the [`DecalEntry`] attached to `id`.
    pub fn decal_mut(&mut self, id: NodeId) -> Option<&mut DecalEntry> {
        self.decals.iter_mut().find(|d| d.node == id)
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::scene::Transform;
    use crate::texture::{Texture2D, TextureId};

    #[test]
    fn decals_follow_their_node_visibility_and_leave_with_it() {
        let mut scene = Scene::new();
        let tex: TextureId = scene.add_texture(Texture2D::solid_rgba8([255, 255, 255, 255], true));
        let group = scene.add_group("wall", Transform::from_xyz(1.0, 2.0, 0.0));
        let decal = scene.add_decal_to(
            group,
            Decal::new(tex)
                .with_xyz(0.5, 0.0, 0.0)
                .with_size(2.0, 1.0, 0.5)
                .with_opacity(0.75)
                .with_visible(false),
        );

        assert_eq!(scene.world_position(decal), Vec3::new(1.5, 2.0, 0.0));
        assert_eq!(scene.decals().len(), 1);
        assert!(!scene.graph().world_visible(decal));

        if let Some(mut node) = scene.node_mut_by_id(decal) {
            node.set_visible(true);
            node.set_xyz(0.0, 1.0, 0.0);
        }
        assert!(scene.graph().world_visible(decal));
        assert_eq!(scene.world_position(decal), Vec3::new(1.0, 3.0, 0.0));

        if let Some(entry) = scene.decal_mut(decal) {
            entry.wetness = 0.6;
        }
        assert!((scene.decals()[0].wetness - 0.6).abs() < 1e-6);

        assert!(scene.remove_node(group));
        assert!(scene.decals().is_empty());

        let d2 = scene.add_decal(Decal::new(tex));
        scene.clear();
        assert!(scene.decals().is_empty());
        assert!(scene.decal_mut(d2).is_none());

        let nrm: TextureId = scene.add_texture(Texture2D::solid_rgba8([128, 128, 255, 255], false));
        let w = scene.add_decal(
            Decal::weathering(tex)
                .with_porosity(0.85)
                .with_stain_opacity(0.2)
                .with_normal_map(nrm)
                .with_normal_scale(1.25),
        );
        let entry = scene.decals().iter().find(|d| d.node == w).expect("entry");
        assert_eq!(entry.mode, crate::decal::DecalMode::Weathering);
        assert!((entry.porosity - 0.85).abs() < 1e-6);
        assert!((entry.stain_opacity - 0.2).abs() < 1e-6);
        assert_eq!(entry.normal_map, Some(nrm));
        assert!((entry.normal_scale - 1.25).abs() < 1e-6);
    }
}
