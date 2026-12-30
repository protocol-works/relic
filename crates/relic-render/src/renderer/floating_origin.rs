//! Double-precision (`f64`) floating-origin coordinate state ([`FloatingOriginState`]) and
//! [`Renderer`] configuration for camera-relative large-world rendering.

use glam::{DMat4, Mat4};
#[cfg(any(feature = "reflector", feature = "water"))]
use relic_core::NodeId;
use relic_core::{Camera, Scene, WorldOrigin};

use super::Renderer;

/// Snapshot of view-scoped floating-origin flags saved across nested offscreen passes.
#[derive(Clone, Copy, Debug)]
pub(super) struct SavedFloatingOriginView {
    active_origin: WorldOrigin,
    camera_already_relative: bool,
}

/// Persistent double-precision floating-origin state owned by [`Renderer`].
#[derive(Debug, Default)]
pub(super) struct FloatingOriginState {
    pub(super) explicit_origin: Option<WorldOrigin>,
    pub(super) camera_relative: bool,
    pub(super) active_origin: WorldOrigin,
    pub(super) camera_already_relative: bool,
    pub(super) outer_composer_origin: Option<WorldOrigin>,
    pub(super) last_composer_origin: Option<WorldOrigin>,
    cached_scene_id: u64,
    cached_placement_stamp: u64,
    cached_origin_bits: [u64; 3],
    rel_worlds_valid: bool,
    dmat_scratch: Vec<DMat4>,
    pub(super) rel_worlds: Vec<Mat4>,
}

impl FloatingOriginState {
    #[inline]
    pub(super) fn needs_shifted_worlds(scene: &Scene, origin: WorldOrigin) -> bool {
        !origin.is_zero() || scene.graph().has_world_origins()
    }

    #[inline]
    pub(super) fn has_shifted_worlds_for(&self, scene: &Scene) -> bool {
        self.rel_worlds_valid && self.cached_scene_id == scene.id()
    }

    pub(super) fn ensure_shifted_worlds(&mut self, scene: &Scene, origin: WorldOrigin) {
        if !Self::needs_shifted_worlds(scene, origin) {
            self.rel_worlds_valid = false;
            return;
        }
        let stamp = scene.graph().placement_stamp();
        let bits = origin.normalized_bits();
        if !self.rel_worlds_valid
            || self.cached_scene_id != scene.id()
            || self.cached_placement_stamp != stamp
            || self.cached_origin_bits != bits
        {
            scene.graph().world_matrices_relative_to(
                origin,
                &mut self.dmat_scratch,
                &mut self.rel_worlds,
            );
            self.cached_scene_id = scene.id();
            self.cached_placement_stamp = stamp;
            self.cached_origin_bits = bits;
            self.rel_worlds_valid = true;
        }
    }
}

impl Renderer {
    /// Builder: overrides the renderer's double-precision [`WorldOrigin`] floating-origin anchor
    /// (`DVec3` / `[f64; 3]`).
    ///
    /// When unset (the default), the renderer automatically honours [`Scene::world_origin`] and
    /// [`Camera::world_origin`] (zero cost when both are [`WorldOrigin::ZERO`]).
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.set_world_origin(origin);
        self
    }

    /// Sets an explicit renderer-level double-precision [`WorldOrigin`] floating-origin anchor,
    /// overriding [`Scene::world_origin`] and [`Camera::world_origin`] until
    /// [`Self::clear_world_origin`] is called.
    #[inline]
    pub fn set_world_origin(&mut self, origin: impl Into<WorldOrigin>) {
        self.floating_origin.explicit_origin = Some(origin.into().sanitized());
    }

    /// Clears any explicit renderer-level [`WorldOrigin`] override so [`Scene::world_origin`] and
    /// [`Camera::world_origin`] (or [`Self::camera_relative_origin`]) govern floating-origin
    /// subtraction.
    #[inline]
    pub fn clear_world_origin(&mut self) {
        self.floating_origin.explicit_origin = None;
    }

    /// Explicit renderer-level [`WorldOrigin`] override, if set.
    #[inline]
    #[must_use]
    pub fn world_origin(&self) -> Option<WorldOrigin> {
        self.floating_origin.explicit_origin
    }

    /// Builder: enables or disables automatic camera-relative floating-origin subtraction
    /// (default `false`).
    ///
    /// When enabled (and no explicit [`Self::set_world_origin`] override is set), every view
    /// automatically centers GPU render space on [`Camera::eye_f64`] in double precision before
    /// uploading `f32` model, view, light, and shadow matrices.
    #[inline]
    #[must_use]
    pub fn with_camera_relative_origin(mut self, enabled: bool) -> Self {
        self.floating_origin.camera_relative = enabled;
        self
    }

    /// Enables or disables automatic camera-relative floating-origin subtraction in place.
    #[inline]
    pub fn set_camera_relative_origin(&mut self, enabled: bool) {
        self.floating_origin.camera_relative = enabled;
    }

    /// Whether automatic camera-relative floating-origin subtraction is enabled.
    #[inline]
    #[must_use]
    pub fn camera_relative_origin(&self) -> bool {
        self.floating_origin.camera_relative
    }

    /// Active double-precision [`WorldOrigin`] resolved for the most recently prepared view
    /// ([`WorldOrigin::ZERO`] when floating origin is inactive).
    #[inline]
    #[must_use]
    pub fn active_world_origin(&self) -> WorldOrigin {
        self.floating_origin.active_origin
    }

    #[inline]
    pub(super) fn resolve_render_origin(&self, scene: &Scene, camera: &Camera) -> WorldOrigin {
        if self.offscreen.is_mirror_pass() {
            return self.floating_origin.active_origin;
        }
        if self.offscreen.pass.is_none()
            && let Some(outer) = self.floating_origin.outer_composer_origin
        {
            return outer;
        }
        if let Some(explicit) = self.floating_origin.explicit_origin {
            return explicit;
        }
        if self.floating_origin.camera_relative {
            return WorldOrigin::from_dvec3(camera.eye_f64()).sanitized();
        }
        if !scene.world_origin.is_zero() {
            return scene.world_origin.sanitized();
        }
        if !camera.world_origin.is_zero() {
            return camera.world_origin.sanitized();
        }
        WorldOrigin::ZERO
    }

    #[inline]
    pub(super) fn save_floating_origin_view_state(&self) -> SavedFloatingOriginView {
        SavedFloatingOriginView {
            active_origin: self.floating_origin.active_origin,
            camera_already_relative: self.floating_origin.camera_already_relative,
        }
    }

    #[inline]
    pub(super) fn restore_floating_origin_view_state(
        &mut self,
        saved: SavedFloatingOriginView,
        keep_active_origin: bool,
    ) {
        self.floating_origin.camera_already_relative = saved.camera_already_relative;
        if !keep_active_origin {
            self.floating_origin.active_origin = saved.active_origin;
        }
    }

    pub(super) fn begin_view_floating_origin(
        &mut self,
        scene: &Scene,
        camera: &Camera,
    ) -> (WorldOrigin, Camera) {
        let origin = self.resolve_render_origin(scene, camera);
        let already_rel = self.floating_origin.camera_already_relative
            || self.offscreen.is_mirror_pass()
            || (self.offscreen.pass.is_none()
                && self.floating_origin.outer_composer_origin.is_some());
        let rel_camera = if already_rel {
            *camera
        } else {
            camera.relative_to(origin.0)
        };
        self.floating_origin.active_origin = origin;
        self.floating_origin.ensure_shifted_worlds(scene, origin);
        (origin, rel_camera)
    }

    #[cfg(feature = "water")]
    #[inline]
    pub(super) fn scene_worlds<'a>(&'a self, scene: &'a Scene) -> &'a [Mat4] {
        if self.floating_origin.has_shifted_worlds_for(scene) {
            self.floating_origin.rel_worlds.as_slice()
        } else {
            scene.graph().world_matrices_slice()
        }
    }

    #[cfg(any(feature = "reflector", feature = "water"))]
    #[inline]
    pub(super) fn scene_world_matrix(&self, scene: &Scene, node: NodeId) -> Mat4 {
        if self.floating_origin.has_shifted_worlds_for(scene) {
            self.floating_origin
                .rel_worlds
                .get(node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY)
        } else {
            scene.world_matrix(node)
        }
    }

    #[inline]
    pub(super) fn take_or_borrow_worlds<'a>(
        &mut self,
        scene: &'a Scene,
        taken: &'a mut Vec<Mat4>,
    ) -> &'a [Mat4] {
        if self.floating_origin.has_shifted_worlds_for(scene) {
            std::mem::swap(&mut self.floating_origin.rel_worlds, taken);
            taken.as_slice()
        } else {
            scene.graph().world_matrices_slice()
        }
    }

    #[inline]
    pub(super) fn restore_taken_worlds(&mut self, mut taken: Vec<Mat4>) {
        if !taken.is_empty() {
            std::mem::swap(&mut self.floating_origin.rel_worlds, &mut taken);
        }
    }
}
