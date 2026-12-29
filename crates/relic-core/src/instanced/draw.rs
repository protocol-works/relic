//! What a renderer compares to tell whether an [`InstancedMesh`] draws differently.

use super::InstancedMesh;
use crate::geometry::Geometry;
use crate::material::StandardMaterial;

/// Everything that decides how a set of instances draws, with the instance data stood in for by
/// its version. Two meshes with equal settings draw the same pixels.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct InstanceDraw<'a> {
    /// The geometry every instance draws.
    pub geometry: &'a Geometry,
    /// The shared material.
    pub material: StandardMaterial,
    /// `[pickable, cast_shadow, receive_shadow, frustum_culled, reflect_in_mirrors]`.
    pub flags: [bool; 5],
    /// [`InstancedMesh::render_order`].
    pub render_order: i32,
    /// Changes with every edit to the instance matrices or tints.
    pub version: u64,
}

impl InstancedMesh {
    /// The settings a renderer compares between frames (see [`InstanceDraw`]).
    ///
    /// Every field is classified here, so adding one fails to compile until it is.
    #[doc(hidden)]
    pub fn draw_settings(&self) -> InstanceDraw<'_> {
        let Self {
            name: _,
            material,
            pickable,
            cast_shadow,
            receive_shadow,
            frustum_culled,
            reflect_in_mirrors,
            render_order,
            geometry,
            // Derived from `geometry`.
            geometry_aabb: _,
            // Counted by `version`.
            lod_levels: _,
            matrices: _,
            colors: _,
            version,
            // Caches for picking and culling.
            writes_since_index: _,
            index: _,
            spare: _,
            pick_geometry: _,
        } = self;
        InstanceDraw {
            geometry,
            material: *material,
            flags: [
                *pickable,
                *cast_shadow,
                *receive_shadow,
                *frustum_culled,
                *reflect_in_mirrors,
            ],
            render_order: *render_order,
            version: *version,
        }
    }
}
