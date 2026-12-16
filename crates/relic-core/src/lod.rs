//! Three.js-style discrete distance Level-of-Detail ([`Lod`], [`LodLevel`], [`LodEntry`])
//! descriptors with optional hysteresis deadbands and conservative union [`Aabb`] bounds.

use glam::{Quat, Vec3};

use crate::geometry::Geometry;
use crate::material::StandardMaterial;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};

#[inline]
fn clamp_non_negative(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn insert_level_sorted(levels: &mut Vec<LodLevel>, min_distance: f32, geometry: Geometry) {
    let min_distance = clamp_non_negative(min_distance);
    let idx = levels.partition_point(|lvl| lvl.min_distance <= min_distance);
    levels.insert(
        idx,
        LodLevel {
            min_distance,
            geometry,
        },
    );
}

fn select_at_distance(levels: &[LodLevel], distance: f32) -> Option<(usize, &Geometry)> {
    let first = levels.first()?;
    let d = clamp_non_negative(distance);
    if let Some((idx, lvl)) = levels
        .iter()
        .enumerate()
        .rfind(|(_, lvl)| lvl.min_distance <= d)
    {
        Some((idx, &lvl.geometry))
    } else {
        Some((0, &first.geometry))
    }
}

fn select_with_hysteresis(
    levels: &[LodLevel],
    distance: f32,
    hysteresis: f32,
    previous_level: Option<usize>,
) -> Option<(usize, &Geometry)> {
    if levels.is_empty() {
        return None;
    }
    let h = clamp_non_negative(hysteresis);
    let Some(prev) = previous_level.filter(|&idx| idx < levels.len()) else {
        return select_at_distance(levels, distance);
    };
    if h <= 0.0 {
        return select_at_distance(levels, distance);
    }

    let d = clamp_non_negative(distance);
    let mut cur = prev;
    while cur + 1 < levels.len() && d >= levels[cur + 1].min_distance + h {
        cur += 1;
    }
    while cur > 0 && d < levels[cur].min_distance - h {
        cur -= 1;
    }
    levels.get(cur).map(|lvl| (cur, &lvl.geometry))
}

fn union_local_aabb(levels: &[LodLevel]) -> Option<Aabb> {
    let mut acc: Option<Aabb> = None;
    for lvl in levels {
        let Some(aabb) = lvl.geometry.local_aabb() else {
            continue;
        };
        acc = Some(match acc {
            None => aabb,
            Some(cur) => Aabb {
                min: cur.min.min(aabb.min),
                max: cur.max.max(aabb.max),
            },
        });
    }
    acc
}

/// One discrete distance threshold and [`Geometry`] tier inside a [`Lod`] or [`LodEntry`].
#[derive(Clone, Debug, PartialEq)]
pub struct LodLevel {
    /// Minimum Euclidean camera-to-object distance (`>= 0.0`) at which this tier activates.
    pub min_distance: f32,
    /// Geometry drawn when this tier is selected.
    pub geometry: Geometry,
}

impl LodLevel {
    /// Creates a level-of-detail tier, clamping `min_distance` to `>= 0.0`.
    pub fn new(min_distance: f32, geometry: Geometry) -> Self {
        Self {
            min_distance: clamp_non_negative(min_distance),
            geometry,
        }
    }
}

/// Three.js-style multi-resolution 3D object (`THREE.LOD` analogue) switching between discrete
/// [`Geometry`] tiers by camera distance.
#[derive(Clone, Debug, PartialEq)]
pub struct Lod {
    /// Optional debug label.
    pub name: String,
    /// Distance tiers sorted ascending by [`LodLevel::min_distance`].
    pub levels: Vec<LodLevel>,
    /// Shared surface PBR material across all detail tiers.
    pub material: StandardMaterial,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional distance deadband (`>= 0.0`, default `0.0`) preventing rapid tier oscillation near
    /// switching thresholds when a previous tier index is tracked.
    pub hysteresis: f32,
    /// Whether the active tier casts shadows into shadow maps (default `true`).
    pub cast_shadow: bool,
    /// Whether the active tier receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether this object participates in scene picking raycasts (default `true`).
    pub pickable: bool,
    /// Whether camera frustum culling may skip this object when offscreen (default `true`).
    pub frustum_culled: bool,
    /// Whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this LOD object
    /// (default `true`).
    pub reflect_in_mirrors: bool,
}

impl Lod {
    /// Creates an empty [`Lod`] container with `material` at [`Transform::IDENTITY`].
    pub fn new(material: StandardMaterial) -> Self {
        Self {
            name: String::from("lod"),
            levels: Vec::new(),
            material,
            transform: Transform::IDENTITY,
            hysteresis: 0.0,
            cast_shadow: true,
            receive_shadow: true,
            pickable: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
        }
    }

    /// Inserts a detail tier at `min_distance` (clamped to `>= 0.0`), keeping [`Self::levels`]
    /// sorted in ascending distance order.
    #[must_use]
    pub fn add_level(mut self, min_distance: f32, geometry: Geometry) -> Self {
        self.push_level(min_distance, geometry);
        self
    }

    /// Builder alias for [`Self::add_level`], inserting a detail tier at `min_distance`.
    #[inline]
    #[must_use]
    pub fn with_level(self, min_distance: f32, geometry: Geometry) -> Self {
        self.add_level(min_distance, geometry)
    }

    /// Inserts a detail tier in place at `min_distance` (clamped to `>= 0.0`), maintaining
    /// ascending [`LodLevel::min_distance`] order.
    pub fn push_level(&mut self, min_distance: f32, geometry: Geometry) {
        insert_level_sorted(&mut self.levels, min_distance, geometry);
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Sets the distance deadband (`>= 0.0`) used by [`Self::select_level_with_hysteresis`].
    #[must_use]
    pub fn with_hysteresis(mut self, hysteresis: f32) -> Self {
        self.hysteresis = clamp_non_negative(hysteresis);
        self
    }

    /// Replaces the local transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets local position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[must_use]
    pub fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets local non-uniform scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale across all three axes.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Controls whether the active tier casts shadows into shadow maps.
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Controls whether the active tier receives shadows from shadow-casting lights.
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Controls whether scene picking raycasts test this LOD object.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether camera frustum culling is enabled for this object.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Controls whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this
    /// object (default `true`).
    #[must_use]
    pub fn with_reflect_in_mirrors(mut self, reflect_in_mirrors: bool) -> Self {
        self.reflect_in_mirrors = reflect_in_mirrors;
        self
    }

    /// Selects the highest-index `(level_index, &Geometry)` whose `min_distance <= distance`
    /// (falling back to level `0` when `distance < levels[0].min_distance`, or `None` if empty).
    pub fn select_level_at_distance(&self, distance: f32) -> Option<(usize, &Geometry)> {
        select_at_distance(&self.levels, distance)
    }

    /// Selects the active `(level_index, &Geometry)` for Euclidean distance `camera_eye.distance(world_pos)`.
    pub fn select_level(&self, camera_eye: Vec3, world_pos: Vec3) -> Option<(usize, &Geometry)> {
        self.select_level_at_distance(camera_eye.distance(world_pos))
    }

    /// Selects the active `(level_index, &Geometry)` at `distance`, applying [`Self::hysteresis`]
    /// around switching boundaries when `previous_level` is `Some`.
    pub fn select_level_with_hysteresis(
        &self,
        distance: f32,
        previous_level: Option<usize>,
    ) -> Option<(usize, &Geometry)> {
        select_with_hysteresis(&self.levels, distance, self.hysteresis, previous_level)
    }

    /// Conservative union local-space [`Aabb`] across all [`Self::levels`] (`None` if empty).
    pub fn local_aabb(&self) -> Option<Aabb> {
        union_local_aabb(&self.levels)
    }

    /// Converts this [`Lod`] descriptor into a scene-attached [`LodEntry`] bound to `node`.
    pub fn into_entry(self, node: NodeId) -> LodEntry {
        LodEntry::from_lod(node, self)
    }
}

/// Stored [`Lod`] attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct LodEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Distance tiers sorted ascending by [`LodLevel::min_distance`].
    pub levels: Vec<LodLevel>,
    /// Shared surface PBR material.
    pub material: StandardMaterial,
    /// Optional distance deadband (`>= 0.0`) preventing boundary oscillation.
    pub hysteresis: f32,
    /// Whether the active tier casts shadows.
    pub cast_shadow: bool,
    /// Whether the active tier receives shadows.
    pub receive_shadow: bool,
    /// Whether scene picking includes this entry.
    pub pickable: bool,
    /// Whether camera frustum culling applies to this entry.
    pub frustum_culled: bool,
    /// Whether planar mirror passes draw this entry.
    pub reflect_in_mirrors: bool,
}

impl LodEntry {
    /// Creates a [`LodEntry`] for `node` from a [`Lod`] builder.
    pub fn from_lod(node: NodeId, lod: Lod) -> Self {
        Self {
            node,
            levels: lod.levels,
            material: lod.material,
            hysteresis: lod.hysteresis,
            cast_shadow: lod.cast_shadow,
            receive_shadow: lod.receive_shadow,
            pickable: lod.pickable,
            frustum_culled: lod.frustum_culled,
            reflect_in_mirrors: lod.reflect_in_mirrors,
        }
    }

    /// Inserts an additional detail tier in ascending [`LodLevel::min_distance`] order.
    pub fn push_level(&mut self, min_distance: f32, geometry: Geometry) {
        insert_level_sorted(&mut self.levels, min_distance, geometry);
    }

    /// Selects the highest-index `(level_index, &Geometry)` whose `min_distance <= distance`
    /// (falling back to level `0` when `distance < levels[0].min_distance`, or `None` if empty).
    pub fn select_level_at_distance(&self, distance: f32) -> Option<(usize, &Geometry)> {
        select_at_distance(&self.levels, distance)
    }

    /// Selects the active `(level_index, &Geometry)` for Euclidean distance `camera_eye.distance(world_pos)`.
    pub fn select_level(&self, camera_eye: Vec3, world_pos: Vec3) -> Option<(usize, &Geometry)> {
        self.select_level_at_distance(camera_eye.distance(world_pos))
    }

    /// Selects the active `(level_index, &Geometry)` at `distance`, applying [`Self::hysteresis`]
    /// when `previous_level` is `Some`.
    pub fn select_level_with_hysteresis(
        &self,
        distance: f32,
        previous_level: Option<usize>,
    ) -> Option<(usize, &Geometry)> {
        select_with_hysteresis(&self.levels, distance, self.hysteresis, previous_level)
    }

    /// Selects the active `(level_index, &Geometry)` for `camera_eye.distance(world_pos)` with
    /// [`Self::hysteresis`] deadband stabilization.
    pub fn select_world_level_with_hysteresis(
        &self,
        camera_eye: Vec3,
        world_pos: Vec3,
        previous_level: Option<usize>,
    ) -> Option<(usize, &Geometry)> {
        self.select_level_with_hysteresis(camera_eye.distance(world_pos), previous_level)
    }

    /// Conservative union local-space [`Aabb`] across all [`Self::levels`] (`None` if empty).
    pub fn local_aabb(&self) -> Option<Aabb> {
        union_local_aabb(&self.levels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{BoxGeometry, SphereGeometry};
    use crate::scene::SceneGraph;

    #[test]
    fn three_tier_lod_sorts_levels_selects_by_distance_and_respects_hysteresis() {
        let high = SphereGeometry::new(1.0, 48);
        let mid = SphereGeometry::new(1.0, 18);
        let low = BoxGeometry::new(1.8, 1.8, 2.4);

        // Add levels out of order and with negative distance to verify clamping + ascending sort.
        let lod = Lod::new(StandardMaterial::gold())
            .with_name("hero_orb_lod")
            .add_level(20.0, low.clone())
            .add_level(-2.0, high.clone())
            .add_level(8.0, mid.clone())
            .with_hysteresis(0.75)
            .with_xyz(1.0, 2.0, -3.0)
            .with_uniform_scale(1.5)
            .with_cast_shadow(true)
            .with_receive_shadow(false)
            .with_pickable(true)
            .with_frustum_culled(true);

        assert_eq!(lod.levels.len(), 3);
        assert!(lod.levels[0].min_distance.abs() < 1e-6);
        assert!((lod.levels[1].min_distance - 8.0).abs() < 1e-6);
        assert!((lod.levels[2].min_distance - 20.0).abs() < 1e-6);

        // Exact discrete distance selection across [0.0, 8.0, 20.0].
        assert_eq!(lod.select_level_at_distance(0.0), Some((0, &high)));
        assert_eq!(lod.select_level_at_distance(7.99), Some((0, &high)));
        assert_eq!(lod.select_level_at_distance(8.0), Some((1, &mid)));
        assert_eq!(lod.select_level_at_distance(19.99), Some((1, &mid)));
        assert_eq!(lod.select_level_at_distance(20.0), Some((2, &low)));
        assert_eq!(lod.select_level_at_distance(120.0), Some((2, &low)));

        // Camera eye -> world position selection.
        let pos = Vec3::new(0.0, 0.0, -10.0);
        assert_eq!(
            lod.select_level(Vec3::new(0.0, 0.0, -5.0), pos),
            Some((0, &high))
        );
        assert_eq!(lod.select_level(Vec3::ZERO, pos), Some((1, &mid)));
        assert_eq!(
            lod.select_level(Vec3::new(0.0, 0.0, 15.0), pos),
            Some((2, &low))
        );

        // Hysteresis deadband (±0.75 around 8.0 and 20.0):
        // From tier 0, crossing 8.0 up to 8.6 stays at tier 0 until >= 8.75.
        assert_eq!(
            lod.select_level_with_hysteresis(8.6, Some(0)),
            Some((0, &high))
        );
        assert_eq!(
            lod.select_level_with_hysteresis(8.75, Some(0)),
            Some((1, &mid))
        );
        // Once at tier 1, dipping below 8.0 down to 7.3 stays at tier 1 until < 7.25.
        assert_eq!(
            lod.select_level_with_hysteresis(7.3, Some(1)),
            Some((1, &mid))
        );
        assert_eq!(
            lod.select_level_with_hysteresis(7.24, Some(1)),
            Some((0, &high))
        );
        // Multi-tier jump from tier 0 straight to 25.0 (>= 20.75) selects tier 2 directly,
        // and jumping back from tier 2 to 3.0 (< 7.25) selects tier 0 directly.
        assert_eq!(
            lod.select_level_with_hysteresis(25.0, Some(0)),
            Some((2, &low))
        );
        assert_eq!(
            lod.select_level_with_hysteresis(19.4, Some(2)),
            Some((2, &low))
        );
        assert_eq!(
            lod.select_level_with_hysteresis(19.2, Some(2)),
            Some((1, &mid))
        );
        assert_eq!(
            lod.select_level_with_hysteresis(3.0, Some(2)),
            Some((0, &high))
        );

        // Union AABB encloses both the r=1.0 spheres (-1..1) and the 1.8x1.8x2.4 box (-0.9..0.9, -1.2..1.2).
        let union = lod.local_aabb().expect("union AABB");
        assert!(union.min.distance(Vec3::new(-1.0, -1.0, -1.2)) < 1e-5);
        assert!(union.max.distance(Vec3::new(1.0, 1.0, 1.2)) < 1e-5);

        // LodEntry mirrors selection and union bounds.
        let mut graph = SceneGraph::new();
        let node = graph.add_root(&lod.name, lod.transform);
        let entry = lod.into_entry(node);
        assert_eq!(entry.node, node);
        assert_eq!(entry.local_aabb(), Some(union));
        assert_eq!(
            entry.select_world_level_with_hysteresis(Vec3::ZERO, pos, Some(0)),
            Some((1, &mid))
        );
    }

    #[test]
    fn empty_and_nonzero_first_threshold_lod_behave_safely() {
        let empty = Lod::new(StandardMaterial::default());
        assert!(empty.select_level_at_distance(5.0).is_none());
        assert!(empty.select_level_with_hysteresis(5.0, Some(0)).is_none());
        assert!(empty.local_aabb().is_none());

        let geom_a = BoxGeometry::cube(1.0);
        let geom_b = BoxGeometry::cube(0.5);
        let shifted = Lod::new(StandardMaterial::default())
            .add_level(4.0, geom_a.clone())
            .add_level(12.0, geom_b.clone());
        // Distances closer than levels[0].min_distance (4.0) clamp cleanly to tier 0.
        assert_eq!(shifted.select_level_at_distance(1.0), Some((0, &geom_a)));
        assert_eq!(shifted.select_level_at_distance(12.5), Some((1, &geom_b)));
    }
}
