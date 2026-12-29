//! What a renderer compares between frames to tell whether a scene entry draws differently.
//!
//! Each comparison destructures its type without `..`, so adding a field fails to compile until
//! the field is classified: compared, counted by something else that is compared, or left out
//! as a cache derived from compared fields. Large shared buffers compare by identity, as a
//! renderer uploads them by identity; line and point data count by
//! [`crate::Scene::primitives_revision`].
//!
//! The `copy_from` methods keep a renderer's copy of an entry that animates every frame (morph
//! weights, a rebuilt ribbon) without allocating: unlike the derived `Clone::clone_from`, they
//! copy field by field into the buffers already held.

use std::sync::Arc;

use crate::environment::EnvironmentConfig;
use crate::geometry::Geometry;
use crate::lod::{LodEntry, LodLevel};
use crate::skin::{Skeleton, SkinnedMeshEntry};
use crate::world::{LineEntry, MeshEntry, PointsEntry, RibbonCurve, VatMeshEntry, VatSource};

/// Whether two `f32`s hold the same bits.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
}

impl Geometry {
    /// Whether `self` and `other` draw the same triangles: custom data by identity, shapes by
    /// value.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Custom(a), Self::Custom(b)) => Arc::ptr_eq(a, b),
            (Self::Custom(_), _) | (_, Self::Custom(_)) => false,
            _ => self == other,
        }
    }
}

impl MeshEntry {
    /// Whether `self` and `other` draw the same pixels where their nodes are placed.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        let Self {
            node,
            geometry,
            material,
            shader,
            morph_targets,
            morph_weights,
            morph_generation,
            pickable,
            cast_shadow,
            receive_shadow,
            frustum_culled,
            reflect_in_mirrors,
            env_probe,
            lightmap,
            // Derived from `morph_targets`.
            morph_max_deltas: _,
        } = self;
        *node == other.node
            && geometry.draws_like(&other.geometry)
            && *material == other.material
            && *shader == other.shader
            && Arc::ptr_eq(morph_targets, &other.morph_targets)
            && *morph_weights == other.morph_weights
            && *morph_generation == other.morph_generation
            && [
                *pickable,
                *cast_shadow,
                *receive_shadow,
                *frustum_culled,
                *reflect_in_mirrors,
            ] == [
                other.pickable,
                other.cast_shadow,
                other.receive_shadow,
                other.frustum_culled,
                other.reflect_in_mirrors,
            ]
            && *env_probe == other.env_probe
            && *lightmap == other.lightmap
    }
}

impl SkinnedMeshEntry {
    /// Whether `self` and `other` draw the same pixels for the same joint placements.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        let Self {
            node,
            base_mesh,
            joints,
            weights,
            morph_targets,
            morph_weights,
            morph_generation,
            skeleton,
            material,
            skinning_mode,
            cast_shadow,
            receive_shadow,
            pickable,
            frustum_culled,
            reflect_in_mirrors,
            lightmap,
            // Derived from the mesh, skin and morph targets.
            base_local_aabb: _,
            joint_local_aabbs: _,
            morph_max_deltas: _,
        } = self;
        *node == other.node
            && Arc::ptr_eq(base_mesh, &other.base_mesh)
            && Arc::ptr_eq(joints, &other.joints)
            && Arc::ptr_eq(weights, &other.weights)
            && Arc::ptr_eq(morph_targets, &other.morph_targets)
            && *morph_weights == other.morph_weights
            && *morph_generation == other.morph_generation
            && *skeleton == other.skeleton
            && *material == other.material
            && *skinning_mode == other.skinning_mode
            && [
                *pickable,
                *cast_shadow,
                *receive_shadow,
                *frustum_culled,
                *reflect_in_mirrors,
            ] == [
                other.pickable,
                other.cast_shadow,
                other.receive_shadow,
                other.frustum_culled,
                other.reflect_in_mirrors,
            ]
            && *lightmap == other.lightmap
    }
}

impl VatSource {
    /// Whether `self` and `other` play the same frame: geometry videos by identity.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Video {
                    video,
                    time,
                    frequency_cutoff,
                },
                Self::Video {
                    video: other,
                    time: other_time,
                    frequency_cutoff: other_cutoff,
                },
            ) => {
                Arc::ptr_eq(video, other)
                    && same(*time, *other_time)
                    && same(*frequency_cutoff, *other_cutoff)
            }
            (
                Self::Texture {
                    texture,
                    cols,
                    rows,
                    bounds,
                },
                Self::Texture {
                    texture: other_texture,
                    cols: other_cols,
                    rows: other_rows,
                    bounds: other_bounds,
                },
            ) => {
                texture == other_texture
                    && (cols, rows) == (other_cols, other_rows)
                    && bounds == other_bounds
            }
            _ => false,
        }
    }
}

impl VatMeshEntry {
    /// Whether `self` and `other` draw the same pixels where their nodes are placed.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        let Self {
            node,
            source,
            subdivision,
            material,
            double_sided,
            pickable,
            cast_shadow,
            receive_shadow,
            frustum_culled,
            reflect_in_mirrors,
            outlined,
            lightmap,
            lightmap_uvs,
        } = self;
        *node == other.node
            && source.draws_like(&other.source)
            && *subdivision == other.subdivision
            && *material == other.material
            && [
                *double_sided,
                *pickable,
                *cast_shadow,
                *receive_shadow,
                *frustum_culled,
                *reflect_in_mirrors,
                *outlined,
            ] == [
                other.double_sided,
                other.pickable,
                other.cast_shadow,
                other.receive_shadow,
                other.frustum_culled,
                other.reflect_in_mirrors,
                other.outlined,
            ]
            && *lightmap == other.lightmap
            && Arc::ptr_eq(lightmap_uvs, &other.lightmap_uvs)
    }
}

impl LodLevel {
    /// Whether `self` and `other` switch at the same threshold to the same geometry.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        let Self {
            min_distance,
            threshold,
            geometry,
        } = self;
        let same_threshold = match (*threshold, other.threshold) {
            (crate::lod::LodThreshold::Distance(a), crate::lod::LodThreshold::Distance(b))
            | (
                crate::lod::LodThreshold::ScreenHeight(a),
                crate::lod::LodThreshold::ScreenHeight(b),
            ) => same(a, b),
            _ => false,
        };
        same(*min_distance, other.min_distance)
            && same_threshold
            && geometry.draws_like(&other.geometry)
    }
}

impl LodEntry {
    /// Whether `self` and `other` draw the same pixels where their nodes are placed.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        let Self {
            node,
            levels,
            material,
            hysteresis,
            cross_fade,
            cast_shadow,
            receive_shadow,
            pickable,
            frustum_culled,
            reflect_in_mirrors,
        } = self;
        *node == other.node
            && levels.len() == other.levels.len()
            && levels
                .iter()
                .zip(&other.levels)
                .all(|(a, b)| a.draws_like(b))
            && *material == other.material
            && same(*hysteresis, other.hysteresis)
            && same(*cross_fade, other.cross_fade)
            && [
                *pickable,
                *cast_shadow,
                *receive_shadow,
                *frustum_culled,
                *reflect_in_mirrors,
            ] == [
                other.pickable,
                other.cast_shadow,
                other.receive_shadow,
                other.frustum_culled,
                other.reflect_in_mirrors,
            ]
    }
}

impl LineEntry {
    /// A copy without the vertices, which count by [`crate::Scene::primitives_revision`]:
    /// equal settings and an equal revision draw the same pixels.
    #[doc(hidden)]
    pub fn draw_settings(&self) -> Self {
        let Self {
            node,
            vertices: _,
            blend_mode,
            depth_write,
            #[cfg(feature = "wide-lines")]
            width,
            #[cfg(feature = "wide-lines")]
            width_world,
            #[cfg(feature = "wide-lines")]
            emissive,
            #[cfg(feature = "wide-lines")]
            glow,
        } = self;
        Self {
            node: *node,
            vertices: Vec::new(),
            blend_mode: *blend_mode,
            depth_write: *depth_write,
            #[cfg(feature = "wide-lines")]
            width: *width,
            #[cfg(feature = "wide-lines")]
            width_world: *width_world,
            #[cfg(feature = "wide-lines")]
            emissive: *emissive,
            #[cfg(feature = "wide-lines")]
            glow: *glow,
        }
    }
}

impl PointsEntry {
    /// A copy without the per-point data, which counts by
    /// [`crate::Scene::primitives_revision`]: equal settings and an equal revision draw the same
    /// pixels.
    #[doc(hidden)]
    pub fn draw_settings(&self) -> Self {
        let Self {
            node,
            positions: _,
            colors: _,
            sizes: _,
            material,
        } = self;
        Self {
            node: *node,
            positions: Vec::new(),
            colors: Vec::new(),
            sizes: Vec::new(),
            material: *material,
        }
    }
}

impl EnvironmentConfig {
    /// Whether `self` and `other` light and fill the background the same: the map by content.
    #[doc(hidden)]
    pub fn draws_like(&self, other: &Self) -> bool {
        let Self {
            map,
            intensity,
            rotation_yaw,
            render_skybox,
            background_blur,
            background_intensity,
        } = self;
        map.content_id() == other.map.content_id()
            && same(*intensity, other.intensity)
            && same(*rotation_yaw, other.rotation_yaw)
            && *render_skybox == other.render_skybox
            && same(*background_blur, other.background_blur)
            && same(*background_intensity, other.background_intensity)
    }
}

impl MeshEntry {
    /// Makes `self` equal to `other`, reusing its buffers.
    #[doc(hidden)]
    pub fn copy_from(&mut self, other: &Self) {
        let Self {
            node,
            geometry,
            material,
            shader,
            morph_targets,
            morph_weights,
            morph_generation,
            pickable,
            cast_shadow,
            receive_shadow,
            frustum_culled,
            reflect_in_mirrors,
            env_probe,
            lightmap,
            morph_max_deltas,
        } = self;
        *node = other.node;
        geometry.clone_from(&other.geometry);
        *material = other.material;
        shader.clone_from(&other.shader);
        morph_targets.clone_from(&other.morph_targets);
        morph_weights.clone_from(&other.morph_weights);
        *morph_generation = other.morph_generation;
        *pickable = other.pickable;
        *cast_shadow = other.cast_shadow;
        *receive_shadow = other.receive_shadow;
        *frustum_culled = other.frustum_culled;
        *reflect_in_mirrors = other.reflect_in_mirrors;
        *env_probe = other.env_probe;
        lightmap.clone_from(&other.lightmap);
        morph_max_deltas.clone_from(&other.morph_max_deltas);
    }
}

impl SkinnedMeshEntry {
    /// Makes `self` equal to `other`, reusing its buffers.
    #[doc(hidden)]
    pub fn copy_from(&mut self, other: &Self) {
        let Self {
            node,
            base_mesh,
            joints,
            weights,
            morph_targets,
            morph_weights,
            morph_generation,
            skeleton,
            material,
            skinning_mode,
            cast_shadow,
            receive_shadow,
            pickable,
            frustum_culled,
            reflect_in_mirrors,
            lightmap,
            base_local_aabb,
            joint_local_aabbs,
            morph_max_deltas,
        } = self;
        *node = other.node;
        base_mesh.clone_from(&other.base_mesh);
        joints.clone_from(&other.joints);
        weights.clone_from(&other.weights);
        morph_targets.clone_from(&other.morph_targets);
        morph_weights.clone_from(&other.morph_weights);
        *morph_generation = other.morph_generation;
        let Skeleton {
            joints: bones,
            inverse_bind_matrices,
        } = skeleton;
        bones.clone_from(&other.skeleton.joints);
        inverse_bind_matrices.clone_from(&other.skeleton.inverse_bind_matrices);
        *material = other.material;
        *skinning_mode = other.skinning_mode;
        *cast_shadow = other.cast_shadow;
        *receive_shadow = other.receive_shadow;
        *pickable = other.pickable;
        *frustum_culled = other.frustum_culled;
        *reflect_in_mirrors = other.reflect_in_mirrors;
        lightmap.clone_from(&other.lightmap);
        *base_local_aabb = other.base_local_aabb;
        joint_local_aabbs.clone_from(&other.joint_local_aabbs);
        morph_max_deltas.clone_from(&other.morph_max_deltas);
    }
}

impl RibbonCurve {
    /// Makes `self` equal to `other`, reusing a polyline's points when both are polylines.
    #[doc(hidden)]
    pub fn copy_from(&mut self, other: &Self) {
        match (&mut *self, other) {
            (
                Self::Polyline {
                    points,
                    closed,
                    width,
                    color,
                },
                Self::Polyline {
                    points: other_points,
                    closed: other_closed,
                    width: other_width,
                    color: other_color,
                },
            ) => {
                points.clone_from(other_points);
                *closed = *other_closed;
                *width = *other_width;
                *color = *other_color;
            }
            _ => *self = other.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BoxGeometry;

    #[test]
    fn shared_buffers_draw_alike_by_identity_and_shapes_by_value() {
        let data = Arc::new(crate::sphere_mesh(1.0, 6, 8));
        let shared = Geometry::from_shared(Arc::clone(&data));
        assert!(shared.draws_like(&Geometry::from_shared(data)));
        let copy = Geometry::custom(crate::sphere_mesh(1.0, 6, 8));
        assert!(!shared.draws_like(&copy), "equal data in another buffer");
        let small = BoxGeometry::new(1.0, 1.0, 1.0);
        assert!(small.draws_like(&small.clone()));
        assert!(!small.draws_like(&BoxGeometry::new(2.0, 1.0, 1.0)));
        assert!(!small.draws_like(&shared));
    }
}
