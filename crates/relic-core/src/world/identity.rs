//! What tells one [`Scene`] from another.

use std::sync::atomic::{AtomicU64, Ordering};

use super::Scene;

/// An id no scene has had before.
pub(super) fn next_scene_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Scene {
    /// Identity of this scene, for renderers that carry something over from one frame to the
    /// next: every scene counts its [`crate::NodeId`]s from the start, so a node alone does not
    /// say whose waves or reflection it is.
    ///
    /// Never `0`, and no other scene shares it except clones of this one. Moving or swapping the
    /// scene and [`Scene::clear`] keep it, as rebuilding a scene in place is not a cut to
    /// another. A scene made anew with [`Scene::new`] every frame has a new one every frame.
    pub fn id(&self) -> u64 {
        self.id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoxGeometry, Mesh, StandardMaterial};

    #[test]
    fn a_scene_keeps_its_id_and_shares_it_only_with_its_clones() {
        let mut scene = Scene::new();
        let other = Scene::default();
        let id = scene.id();
        assert_ne!(id, 0);
        assert_ne!(id, other.id());
        assert_eq!(scene.clone().id(), id);

        scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold()));
        scene.clear();
        assert_eq!(scene.id(), id, "cleared to be rebuilt in place");

        let mut lent = Scene::new();
        std::mem::swap(&mut lent, &mut scene);
        assert_eq!(lent.id(), id, "lent to someone else");
    }
}
