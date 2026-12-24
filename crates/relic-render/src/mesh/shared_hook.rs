//! Moves a mesh pass over to the shared pipelines of other formats or of another colour hook.

use std::sync::{Arc, OnceLock};

use super::{InstancedMeshPass, SharedMeshPipelines};

impl InstancedMeshPass {
    /// Draws with `shared` from now on. The scene bind groups stay only if their layout does.
    pub(crate) fn set_shared(&mut self, shared: Arc<SharedMeshPipelines>) {
        if !Arc::ptr_eq(self.shared.resources(), shared.resources()) {
            self.default_scene_bg = OnceLock::new();
            self.cached_lit_scene_bg = None;
            self.scene_bg_generation = self.scene_bg_generation.wrapping_add(1);
        }
        self.shared = shared;
    }
}
