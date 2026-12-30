//! Double-precision (`f64`) floating-origin coordinate anchor ([`WorldOrigin`]) and large-world
//! relative-to-origin transform helpers for [`Scene`], [`SceneGraph`], [`Camera`], [`Mesh`],
//! [`Lod`], [`Sprite`], [`PointLight`], [`SpotLight`], and [`NodeMut`].
//!
//! Open worlds spanning hundreds or thousands of kilometres suffer from IEEE-754 `f32` precision
//! exhaustion (`1 ULP = 6.25 cm` at `1,000 km`), causing severe vertex swimming and shadow-map
//! snapping. Attaching a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`, defaulting to
//! [`WorldOrigin::ZERO`] with zero overhead when unused) lets the renderer subtract the active
//! world/camera anchor on the CPU in `f64` before uploading `f32` model, view, light, and shadow
//! matrices to the GPU.

use std::ops::{Deref, DerefMut};

use glam::{DMat4, DVec3, DVec4, Mat4, Vec3, Vec4};

use crate::camera::{Camera, OrthographicCamera, PerspectiveCamera};
use crate::lod::Lod;
use crate::material::{PointLight, SpotLight};
use crate::scene::{NodeId, SceneGraph, Transform};
use crate::world::{Group, Mesh, NodeMut, Scene, Sprite};

/// Double-precision (`f64`) 3D world-space coordinate anchor (`[f64; 3]` / [`DVec3`]) for
/// camera-relative / floating-origin large-world rendering.
///
/// Defaults to [`Self::ZERO`] (`DVec3::ZERO`), incurring zero runtime cost when unused.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldOrigin(pub DVec3);

impl WorldOrigin {
    /// Origin at `(0.0, 0.0, 0.0)` (disabled / identity floating origin).
    pub const ZERO: Self = Self(DVec3::ZERO);

    /// Creates a [`WorldOrigin`] from double-precision `(x, y, z)` coordinates in metres.
    #[inline]
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self(DVec3::new(x, y, z))
    }

    /// Wraps a [`DVec3`] into a [`WorldOrigin`].
    #[inline]
    #[must_use]
    pub const fn from_dvec3(origin: DVec3) -> Self {
        Self(origin)
    }

    /// Creates a [`WorldOrigin`] from a `[f64; 3]` array.
    #[inline]
    #[must_use]
    pub const fn from_array(xyz: [f64; 3]) -> Self {
        Self(DVec3::from_array(xyz))
    }

    /// Underlying double-precision [`DVec3`].
    #[inline]
    #[must_use]
    pub const fn as_dvec3(self) -> DVec3 {
        self.0
    }

    /// Double-precision `[x, y, z]` array representation.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f64; 3] {
        self.0.to_array()
    }

    /// Returns `true` when all three coordinates are exact zero (`DVec3::ZERO`).
    #[inline]
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.0 == DVec3::ZERO
    }

    /// Replaces any non-finite coordinate (`NaN` / `±Inf`) with `0.0`.
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self(DVec3::new(
            if self.0.x.is_finite() { self.0.x } else { 0.0 },
            if self.0.y.is_finite() { self.0.y } else { 0.0 },
            if self.0.z.is_finite() { self.0.z } else { 0.0 },
        ))
    }

    /// Subtracts this origin from an absolute double-precision `world_pos` in `f64` before
    /// narrowing to single-precision [`Vec3`].
    #[inline]
    #[must_use]
    pub fn relative_f32(self, world_pos: DVec3) -> Vec3 {
        (world_pos - self.0).as_vec3()
    }

    /// Shifts a single-precision local offset `local_pos` anchored at `anchor` into coordinates
    /// relative to `self`, performing `(anchor - self) + local_pos` in `f64` before narrowing to
    /// [`Vec3`].
    #[inline]
    #[must_use]
    pub fn shift_anchored(self, anchor: Self, local_pos: Vec3) -> Vec3 {
        ((anchor.0 - self.0) + local_pos.as_dvec3()).as_vec3()
    }

    /// Raw 64-bit IEEE-754 bit patterns of `[x, y, z]` (with `-0.0` normalized to `+0.0`) for
    /// deterministic cache keying.
    #[inline]
    #[must_use]
    pub fn normalized_bits(self) -> [u64; 3] {
        let norm = |v: f64| {
            if v == 0.0 {
                0.0_f64.to_bits()
            } else {
                v.to_bits()
            }
        };
        [norm(self.0.x), norm(self.0.y), norm(self.0.z)]
    }
}

impl Deref for WorldOrigin {
    type Target = DVec3;

    #[inline]
    fn deref(&self) -> &DVec3 {
        &self.0
    }
}

impl DerefMut for WorldOrigin {
    #[inline]
    fn deref_mut(&mut self) -> &mut DVec3 {
        &mut self.0
    }
}

impl From<DVec3> for WorldOrigin {
    #[inline]
    fn from(v: DVec3) -> Self {
        Self(v).sanitized()
    }
}

impl From<[f64; 3]> for WorldOrigin {
    #[inline]
    fn from(xyz: [f64; 3]) -> Self {
        Self::from_array(xyz).sanitized()
    }
}

impl From<Vec3> for WorldOrigin {
    #[inline]
    fn from(v: Vec3) -> Self {
        Self(v.as_dvec3()).sanitized()
    }
}

impl From<WorldOrigin> for DVec3 {
    #[inline]
    fn from(origin: WorldOrigin) -> Self {
        origin.0
    }
}

impl From<WorldOrigin> for [f64; 3] {
    #[inline]
    fn from(origin: WorldOrigin) -> Self {
        origin.0.to_array()
    }
}

impl SceneGraph {
    /// Returns `true` if any node in this graph has been assigned a non-zero double-precision
    /// [`WorldOrigin`] anchor.
    #[inline]
    pub fn has_world_origins(&self) -> bool {
        !self.node_origins.is_empty()
    }

    /// Returns the double-precision [`WorldOrigin`] anchor attached to `id`
    /// ([`WorldOrigin::ZERO`] when unset or if `id` is unknown/stale).
    #[inline]
    pub fn node_world_origin(&self, id: NodeId) -> WorldOrigin {
        if !self.is_live(id) {
            return WorldOrigin::ZERO;
        }
        self.node_origins
            .get(id.index())
            .copied()
            .map_or(WorldOrigin::ZERO, WorldOrigin)
    }

    /// Sets `id`'s double-precision [`WorldOrigin`] anchor in place; returns `false` if `id` is
    /// unknown or stale.
    ///
    /// Allocates the sparse `f64` anchor table lazily on the first non-zero origin so standard
    /// scenes pay zero memory or CPU overhead.
    pub fn set_world_origin(&mut self, id: NodeId, origin: impl Into<WorldOrigin>) -> bool {
        if !self.is_live(id) {
            return false;
        }
        let next = origin.into().sanitized();
        let idx = id.index();
        if next.is_zero() && self.node_origins.is_empty() {
            return true;
        }
        if self.node_origins.len() <= idx {
            self.node_origins.resize(self.slots.len(), DVec3::ZERO);
        }
        let cur = self.node_origins[idx];
        if cur.x.to_bits() != next.0.x.to_bits()
            || cur.y.to_bits() != next.0.y.to_bits()
            || cur.z.to_bits() != next.0.z.to_bits()
        {
            self.node_origins[idx] = next.0;
            if next.is_zero() && self.node_origins.iter().all(|&o| o == DVec3::ZERO) {
                self.node_origins.clear();
            }
            self.mark_node_dirty(idx, false, true);
        }
        true
    }

    /// Composed double-precision (`f64`) world-space matrix of `id`
    /// ([`DMat4::IDENTITY`] for an unknown or stale id).
    pub fn world_matrix_f64(&self, id: NodeId) -> DMat4 {
        if !self.is_live(id) {
            return DMat4::IDENTITY;
        }
        let Some(node) = self.slots.get(id.index()).and_then(Option::as_ref) else {
            return DMat4::IDENTITY;
        };
        let anchor = self
            .node_origins
            .get(id.index())
            .copied()
            .unwrap_or(DVec3::ZERO);
        let local_pos = anchor + node.transform.position.as_dvec3();
        let local = DMat4::from_scale_rotation_translation(
            node.transform.scale.as_dvec3(),
            node.transform.rotation.as_dquat(),
            local_pos,
        );
        match node.parent {
            Some(p) if p.index() < id.index() => self.world_matrix_f64(p) * local,
            _ => local,
        }
    }

    /// Composed double-precision (`f64`) world-space origin of `id`
    /// ([`DVec3::ZERO`] for an unknown or stale id).
    #[inline]
    pub fn world_position_f64(&self, id: NodeId) -> DVec3 {
        self.world_matrix_f64(id).w_axis.truncate()
    }

    /// Composed single-precision [`Mat4`] of `id` with `render_origin` subtracted in `f64` from
    /// its world translation before narrowing to `f32`.
    #[inline]
    pub fn world_matrix_relative_to(
        &self,
        id: NodeId,
        render_origin: impl Into<WorldOrigin>,
    ) -> Mat4 {
        let ro = render_origin.into().sanitized().0;
        if ro == DVec3::ZERO && self.node_origins.is_empty() {
            return self.world_matrix(id);
        }
        let mut dm = self.world_matrix_f64(id);
        dm.w_axis = DVec4::new(
            dm.w_axis.x - ro.x,
            dm.w_axis.y - ro.y,
            dm.w_axis.z - ro.z,
            dm.w_axis.w,
        );
        dm.as_mat4()
    }

    /// Populates `out` (indexed by [`NodeId::index`]) with every arena slot's world [`Mat4`]
    /// evaluated in double precision (`f64`) and shifted by `-render_origin` before narrowing to
    /// `f32` (`O(n)` single forward sweep, zero heap allocations once `out` is warm).
    pub fn world_matrices_relative_to(
        &self,
        render_origin: impl Into<WorldOrigin>,
        dmat_scratch: &mut Vec<DMat4>,
        out: &mut Vec<Mat4>,
    ) {
        let ro = render_origin.into().sanitized().0;
        let len = self.slots.len();
        dmat_scratch.clear();
        dmat_scratch.reserve(len);
        out.clear();
        out.reserve(len);

        for i in 0..len {
            let Some(node) = self.slots[i].as_ref() else {
                dmat_scratch.push(DMat4::IDENTITY);
                out.push(Mat4::IDENTITY);
                continue;
            };
            let anchor = self.node_origins.get(i).copied().unwrap_or(DVec3::ZERO);
            let local_pos = anchor + node.transform.position.as_dvec3();
            let t = node.transform;
            let local = if t.rotation == glam::Quat::IDENTITY && t.scale == Vec3::ONE {
                DMat4::from_translation(local_pos)
            } else {
                DMat4::from_scale_rotation_translation(
                    t.scale.as_dvec3(),
                    t.rotation.as_dquat(),
                    local_pos,
                )
            };
            let abs_world = match node.parent.and_then(|p| dmat_scratch.get(p.index())) {
                Some(parent) if *parent == DMat4::IDENTITY => local,
                Some(parent)
                    if parent.x_axis == DVec4::X
                        && parent.y_axis == DVec4::Y
                        && parent.z_axis == DVec4::Z
                        && parent.w_axis.w.to_bits() == 1.0_f64.to_bits() =>
                {
                    let mut m = local;
                    m.w_axis.x += parent.w_axis.x;
                    m.w_axis.y += parent.w_axis.y;
                    m.w_axis.z += parent.w_axis.z;
                    m
                }
                Some(parent) => *parent * local,
                None => local,
            };
            dmat_scratch.push(abs_world);

            let mut rel = abs_world;
            rel.w_axis.x -= ro.x;
            rel.w_axis.y -= ro.y;
            rel.w_axis.z -= ro.z;
            out.push(rel.as_mat4());
        }
    }
}

impl Scene {
    /// Configures the scene's double-precision [`WorldOrigin`] floating-origin anchor
    /// (default [`WorldOrigin::ZERO`], zero cost when zero).
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }

    /// Updates the scene's double-precision [`WorldOrigin`] floating-origin anchor in place.
    #[inline]
    pub fn set_world_origin(&mut self, origin: impl Into<WorldOrigin>) {
        self.world_origin = origin.into().sanitized();
    }

    /// Active scene-level double-precision [`WorldOrigin`] anchor.
    #[inline]
    #[must_use]
    pub fn world_origin(&self) -> WorldOrigin {
        self.world_origin
    }

    /// Sets `id`'s double-precision [`WorldOrigin`] world anchor in place; returns `false` if
    /// `id` is unknown or stale.
    #[inline]
    pub fn set_node_world_origin(&mut self, id: NodeId, origin: impl Into<WorldOrigin>) -> bool {
        self.invalidate_mesh_pick_tlas();
        self.graph_mut().set_world_origin(id, origin)
    }

    /// Returns `id`'s double-precision [`WorldOrigin`] world anchor ([`WorldOrigin::ZERO`] if unset).
    #[inline]
    #[must_use]
    pub fn node_world_origin(&self, id: NodeId) -> WorldOrigin {
        self.graph().node_world_origin(id)
    }

    /// Adds a root transform group anchored at a double-precision `origin` (`DVec3` / `[f64; 3]`).
    pub fn add_group_with_origin(
        &mut self,
        name: impl Into<String>,
        origin: impl Into<WorldOrigin>,
        transform: Transform,
    ) -> Group {
        let group = self.add_group(name, transform);
        let _ = self.set_node_world_origin(group, origin);
        group
    }

    pub(crate) fn add_anchored_node(
        &mut self,
        parent: Option<Group>,
        name: impl Into<String>,
        transform: Transform,
        origin: WorldOrigin,
    ) -> NodeId {
        let node = match parent {
            Some(p) => self.graph_mut().add_child(p, name, transform),
            None => self.graph_mut().add_root(name, transform),
        };
        if !origin.is_zero() {
            let _ = self.graph_mut().set_world_origin(node, origin);
        }
        node
    }

    /// Composed double-precision (`f64`) world-space position of `id`.
    #[inline]
    #[must_use]
    pub fn world_position_f64(&self, id: NodeId) -> DVec3 {
        self.graph().world_position_f64(id)
    }

    /// Composed single-precision [`Mat4`] of `id` relative to `render_origin` (evaluated in `f64`
    /// before narrowing to `f32`).
    #[inline]
    #[must_use]
    pub fn world_matrix_relative_to(
        &self,
        id: NodeId,
        render_origin: impl Into<WorldOrigin>,
    ) -> Mat4 {
        self.graph().world_matrix_relative_to(id, render_origin)
    }
}

impl NodeMut<'_> {
    /// Sets this node's double-precision [`WorldOrigin`] world anchor (`DVec3` / `[f64; 3]`).
    #[inline]
    pub fn set_world_origin(&mut self, origin: impl Into<WorldOrigin>) -> &mut Self {
        let _ = self.scene.set_node_world_origin(self.id, origin);
        self
    }

    /// Double-precision [`WorldOrigin`] world anchor attached to this node.
    #[inline]
    #[must_use]
    pub fn world_origin(&self) -> WorldOrigin {
        self.scene.node_world_origin(self.id)
    }
}

impl Mesh {
    /// Anchors this mesh at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`), keeping
    /// [`Self::transform`] as a full-precision local offset relative to that anchor.
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }
}

impl Lod {
    /// Anchors this multi-resolution object at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`).
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }
}

impl Sprite {
    /// Anchors this billboard sprite at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`).
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }
}

impl crate::world::LineSegments {
    /// Anchors these line segments at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`).
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }
}

impl crate::world::Points {
    /// Anchors this point cloud at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`).
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }
}

impl PointLight {
    /// Anchors this point light at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`),
    /// keeping [`Self::position`] as a local offset relative to that anchor.
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }

    /// Absolute double-precision (`f64`) world-space light position (`world_origin + position`).
    #[inline]
    #[must_use]
    pub fn position_f64(&self) -> DVec3 {
        self.world_origin.0 + self.position.as_dvec3()
    }

    /// Single-precision light position relative to `render_origin`, computed in `f64`.
    #[inline]
    #[must_use]
    pub fn relative_position(&self, render_origin: DVec3) -> Vec3 {
        if self.world_origin.is_zero() && render_origin == DVec3::ZERO {
            return self.position;
        }
        ((self.world_origin.0 - render_origin) + self.position.as_dvec3()).as_vec3()
    }
}

impl SpotLight {
    /// Anchors this spotlight at a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`),
    /// keeping [`Self::position`] as a local offset relative to that anchor.
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }

    /// Absolute double-precision (`f64`) world-space cone origin (`world_origin + position`).
    #[inline]
    #[must_use]
    pub fn position_f64(&self) -> DVec3 {
        self.world_origin.0 + self.position.as_dvec3()
    }

    /// Single-precision cone origin relative to `render_origin`, computed in `f64`.
    #[inline]
    #[must_use]
    pub fn relative_position(&self, render_origin: DVec3) -> Vec3 {
        if self.world_origin.is_zero() && render_origin == DVec3::ZERO {
            return self.position;
        }
        ((self.world_origin.0 - render_origin) + self.position.as_dvec3()).as_vec3()
    }
}

impl Camera {
    /// Attaches a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`) coordinate anchor to
    /// this camera, interpreting [`Self::eye`] and [`Self::target`] as full-precision local
    /// offsets relative to that anchor.
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.world_origin = origin.into().sanitized();
        self
    }

    /// Aims the camera using absolute double-precision (`f64`) `eye` and `target` world
    /// coordinates, automatically anchoring [`Self::world_origin`] at `eye` (`self.eye = ZERO`,
    /// `self.target = (target - eye) as Vec3`) so view and projection matrices retain full
    /// sub-millimetre precision even millions of metres from `(0, 0, 0)`.
    #[inline]
    #[must_use]
    pub fn look_at_f64(mut self, eye: DVec3, target: DVec3) -> Self {
        let safe_eye = WorldOrigin(eye).sanitized().0;
        let safe_target = WorldOrigin(target).sanitized().0;
        self.world_origin = WorldOrigin(safe_eye);
        self.eye = Vec3::ZERO;
        self.target = (safe_target - safe_eye).as_vec3();
        self
    }

    /// Absolute double-precision (`f64`) world-space eye coordinate (`world_origin + eye`).
    #[inline]
    #[must_use]
    pub fn eye_f64(&self) -> DVec3 {
        self.world_origin.0 + self.eye.as_dvec3()
    }

    /// Absolute double-precision (`f64`) world-space look-at target (`world_origin + target`).
    #[inline]
    #[must_use]
    pub fn target_f64(&self) -> DVec3 {
        self.world_origin.0 + self.target.as_dvec3()
    }

    /// Returns an equivalent single-precision [`Camera`] expressed in the coordinate frame of
    /// `render_origin`, performing `(self.world_origin - render_origin) + local` in `f64` before
    /// narrowing to `f32`.
    #[inline]
    #[must_use]
    pub fn relative_to(&self, render_origin: DVec3) -> Self {
        if self.world_origin.is_zero() && render_origin == DVec3::ZERO {
            return *self;
        }
        let delta = self.world_origin.0 - render_origin;
        let clip_plane = self.clip_plane.map(|plane| {
            let n = plane.truncate().as_dvec3();
            // `n · p_abs + d >= 0` with `p_abs = p_rel + (render_origin - self.world_origin)` =>
            // `n · p_rel + (d - n · delta) >= 0`.
            let shifted_d = (f64::from(plane.w) - n.dot(delta)) as f32;
            Vec4::new(plane.x, plane.y, plane.z, shifted_d)
        });
        Self {
            eye: (delta + self.eye.as_dvec3()).as_vec3(),
            target: (delta + self.target.as_dvec3()).as_vec3(),
            up: self.up,
            projection: self.projection,
            clip_plane,
            jitter: self.jitter,
            world_origin: WorldOrigin::ZERO,
        }
    }
}

impl PerspectiveCamera {
    /// Attaches a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`) coordinate anchor.
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.0 = self.0.with_world_origin(origin);
        self
    }

    /// Positions the camera using absolute double-precision (`f64`) `eye` and `target` world
    /// coordinates (see [`Camera::look_at_f64`]).
    #[inline]
    #[must_use]
    pub fn look_at_f64(mut self, eye: DVec3, target: DVec3) -> Self {
        self.0 = self.0.look_at_f64(eye, target);
        self
    }
}

impl OrthographicCamera {
    /// Attaches a double-precision [`WorldOrigin`] (`DVec3` / `[f64; 3]`) coordinate anchor.
    #[inline]
    #[must_use]
    pub fn with_world_origin(mut self, origin: impl Into<WorldOrigin>) -> Self {
        self.0 = self.0.with_world_origin(origin);
        self
    }

    /// Positions the camera using absolute double-precision (`f64`) `eye` and `target` world
    /// coordinates (see [`Camera::look_at_f64`]).
    #[inline]
    #[must_use]
    pub fn look_at_f64(mut self, eye: DVec3, target: DVec3) -> Self {
        self.0 = self.0.look_at_f64(eye, target);
        self
    }
}

#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::*;
    use crate::{BoxGeometry, StandardMaterial};

    #[test]
    fn default_world_origin_is_zero_and_allocates_nothing_in_scene_graph() {
        let scene = Scene::new();
        assert!(scene.world_origin().is_zero());
        assert!(!scene.graph().has_world_origins());

        let cam = PerspectiveCamera::new(0.8, 1.5, 0.1, 100.0).into_camera();
        assert!(cam.world_origin.is_zero());
        assert_eq!(cam.relative_to(DVec3::ZERO), cam);
    }

    #[test]
    fn floating_origin_preserves_exact_sub_millimetre_relative_matrices_at_1000_km() {
        let far = DVec3::new(1_000_000.0, 0.0, 1_000_000.0);
        let local_offset = Vec3::new(1.234_567, 0.456_789, -2.345_678);
        let rot = Quat::from_rotation_y(0.63);
        let scale = Vec3::new(1.2, 0.85, 1.4);

        let mut near_scene = Scene::new();
        let near_group = near_scene.add_group("tile", Transform::IDENTITY);
        let near_mesh = near_scene.add_mesh_to(
            near_group,
            Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::default()).with_transform(
                Transform::from_translation(local_offset)
                    .with_rotation(rot)
                    .with_scale(scale),
            ),
        );

        let mut far_scene = Scene::new().with_world_origin(far);
        let far_group = far_scene.add_group_with_origin("tile", far, Transform::IDENTITY);
        let far_mesh = far_scene.add_mesh_to(
            far_group,
            Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::default()).with_transform(
                Transform::from_translation(local_offset)
                    .with_rotation(rot)
                    .with_scale(scale),
            ),
        );

        let abs_pos = far_scene.world_position_f64(far_mesh);
        assert!((abs_pos - (far + local_offset.as_dvec3())).length() < 1e-7);

        let near_m = near_scene.world_matrix(near_mesh);
        let far_rel_m = far_scene.world_matrix_relative_to(far_mesh, far);
        assert_eq!(
            near_m, far_rel_m,
            "1,000 km relative matrix must be bit-identical"
        );

        let mut dmat_scratch = Vec::new();
        let mut rel_worlds = Vec::new();
        far_scene
            .graph()
            .world_matrices_relative_to(far, &mut dmat_scratch, &mut rel_worlds);
        assert_eq!(rel_worlds[far_mesh.index()], near_m);

        let eye_local = Vec3::new(0.35, 2.15, 5.45);
        let target_local = Vec3::new(-0.15, 0.75, 0.05);
        let cam_near = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.05, 500.0)
            .look_at(eye_local, target_local)
            .into_camera();
        let cam_far_anchored = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.05, 500.0)
            .with_world_origin(far)
            .look_at(eye_local, target_local)
            .into_camera();
        assert_eq!(cam_far_anchored.relative_to(far), cam_near);

        let cam_far_f64 = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.05, 500.0)
            .look_at_f64(far + eye_local.as_dvec3(), far + target_local.as_dvec3())
            .into_camera();
        let rel_f64 = cam_far_f64.relative_to(far);
        assert!(rel_f64.eye.distance(cam_near.eye) < 1e-6);
        assert!(rel_f64.target.distance(cam_near.target) < 1e-6);
    }
}
