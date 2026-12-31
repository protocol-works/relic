//! Three.js-style discrete distance and screen-space coverage Level-of-Detail ([`Lod`],
//! [`LodLevel`], [`LodThreshold`], [`LodSelection`], [`LodEntry`]) descriptors with optional
//! hysteresis deadbands, dithered cross-fade bands, and conservative union [`Aabb`] bounds.

use glam::{Mat4, Quat, Vec3};

use crate::camera::{Camera, Projection};
use crate::cull::bounding_sphere_of_aabb;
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

#[inline]
fn clamp_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn clamp_screen_height(value: f32) -> f32 {
    if value.is_nan() { 0.0 } else { value.max(0.0) }
}

/// Threshold criterion controlling when a [`LodLevel`] activates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LodThreshold {
    /// Minimum Euclidean camera-to-object distance (`>= 0.0`) at which this tier activates.
    ///
    /// Tiers are ordered ascending by distance (higher index = farther / coarser).
    Distance(f32),
    /// Maximum projected bounding-sphere height fraction
    /// (`world_radius / (distance * tan(fov_y / 2))` for perspective cameras, or
    /// `world_radius / half_height` for orthographic cameras; `>= 0.0`) at or below which this
    /// tier activates.
    ///
    /// Independent of field of view and viewport resolution. Tiers are ordered descending by
    /// screen height (higher index = smaller on screen / coarser).
    ScreenHeight(f32),
}

impl LodThreshold {
    /// Sanitizes the threshold value to a valid non-negative range.
    #[inline]
    pub fn sanitized(self) -> Self {
        match self {
            Self::Distance(d) => Self::Distance(clamp_non_negative(d)),
            Self::ScreenHeight(h) => Self::ScreenHeight(clamp_screen_height(h)),
        }
    }

    /// Raw numeric threshold value (world-space distance or screen-height fraction).
    #[inline]
    pub fn value(self) -> f32 {
        match self {
            Self::Distance(v) | Self::ScreenHeight(v) => v,
        }
    }
}

/// Result of evaluating a [`Lod`] or [`LodEntry`] for a given camera view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LodSelection<'a> {
    /// A single fully opaque detail tier is active (no cross-fade).
    Single {
        /// Active tier index in `levels`.
        level: usize,
        /// Active geometry.
        geometry: &'a Geometry,
    },
    /// The object lies inside the cross-fade transition band between two adjacent tiers.
    CrossFade {
        /// Higher-detail (nearer / larger on screen) outgoing tier index.
        from_level: usize,
        /// Higher-detail outgoing geometry (dither coverage `1.0 - blend`).
        from_geometry: &'a Geometry,
        /// Lower-detail (farther / smaller on screen) incoming tier index.
        to_level: usize,
        /// Lower-detail incoming geometry (dither coverage `blend`).
        to_geometry: &'a Geometry,
        /// Transition progress in `(0.0, 1.0)`: `0.0` = 100% `from`, `1.0` = 100% `to`.
        blend: f32,
    },
}

impl<'a> LodSelection<'a> {
    /// Primary tier index and geometry (the higher-weight tier during a cross-fade).
    #[inline]
    pub fn primary(self) -> (usize, &'a Geometry) {
        match self {
            Self::Single { level, geometry } => (level, geometry),
            Self::CrossFade {
                from_level,
                from_geometry,
                to_level,
                to_geometry,
                blend,
            } => {
                if blend < 0.5 {
                    (from_level, from_geometry)
                } else {
                    (to_level, to_geometry)
                }
            }
        }
    }
}

/// Projects a world-space bounding sphere (`world_center`, `world_radius`) onto `camera` and
/// returns its vertical height as a fraction of the viewport height:
/// `world_radius / (distance * tan(fov_y / 2))` for perspective cameras, or
/// `world_radius / half_height` for orthographic cameras.
///
/// Returns `0.0` for degenerate/non-positive radii and `f32::INFINITY` when the camera lies at
/// the sphere center.
pub fn projected_screen_height(camera: &Camera, world_center: Vec3, world_radius: f32) -> f32 {
    if !world_radius.is_finite() || world_radius <= 0.0 {
        return 0.0;
    }
    match camera.projection {
        Projection::Perspective { fov_y_rad, .. } => {
            let half_tan = (fov_y_rad * 0.5).tan();
            let dist = camera.eye.distance(world_center);
            let denom = dist * half_tan;
            if !denom.is_finite() || denom <= 1e-6 {
                f32::INFINITY
            } else {
                world_radius / denom
            }
        }
        Projection::AsymmetricPerspective { fov, .. } => {
            let (_, _, tan_u, tan_d) = fov.tan_bounds();
            let half_tan = (tan_u - tan_d) * 0.5;
            let dist = camera.eye.distance(world_center);
            let denom = dist * half_tan;
            if !denom.is_finite() || denom <= 1e-6 {
                f32::INFINITY
            } else {
                world_radius / denom
            }
        }
        Projection::Orthographic { half_height, .. } => {
            if !half_height.is_finite() || half_height <= 1e-6 {
                f32::INFINITY
            } else {
                world_radius / half_height
            }
        }
    }
}

fn insert_level_threshold_sorted(
    levels: &mut Vec<LodLevel>,
    threshold: LodThreshold,
    geometry: Geometry,
) {
    let threshold = threshold.sanitized();
    let idx = match threshold {
        LodThreshold::Distance(d) => levels.partition_point(|lvl| lvl.threshold.value() <= d),
        LodThreshold::ScreenHeight(h) => levels.partition_point(|lvl| lvl.threshold.value() >= h),
    };
    let min_distance = match threshold {
        LodThreshold::Distance(d) => d,
        LodThreshold::ScreenHeight(_) => 0.0,
    };
    levels.insert(
        idx,
        LodLevel {
            min_distance,
            threshold,
            geometry,
        },
    );
}

fn insert_level_sorted(levels: &mut Vec<LodLevel>, min_distance: f32, geometry: Geometry) {
    insert_level_threshold_sorted(levels, LodThreshold::Distance(min_distance), geometry);
}

fn uses_screen_height(levels: &[LodLevel]) -> bool {
    levels
        .iter()
        .any(|lvl| matches!(lvl.threshold, LodThreshold::ScreenHeight(_)))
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

fn select_at_screen_height(levels: &[LodLevel], screen_height: f32) -> Option<(usize, &Geometry)> {
    let first = levels.first()?;
    let h = clamp_screen_height(screen_height);
    if let Some((idx, lvl)) = levels
        .iter()
        .enumerate()
        .rfind(|(_, lvl)| h <= lvl.threshold.value())
    {
        Some((idx, &lvl.geometry))
    } else {
        Some((0, &first.geometry))
    }
}

fn evaluate_distance(
    levels: &[LodLevel],
    distance: f32,
    cross_fade: f32,
) -> Option<LodSelection<'_>> {
    let (idx, geom) = select_at_distance(levels, distance)?;
    let cf = clamp_unit(cross_fade);
    if cf <= 0.0 || levels.len() < 2 {
        return Some(LodSelection::Single {
            level: idx,
            geometry: geom,
        });
    }
    let d = clamp_non_negative(distance);
    let candidates = [idx.checked_sub(0).filter(|&b| b > 0), Some(idx + 1)];
    for b in candidates.into_iter().flatten() {
        if b == 0 || b >= levels.len() {
            continue;
        }
        let t_b = levels[b].min_distance;
        let left_span = (t_b - levels[b - 1].min_distance).max(0.0);
        let right_span = if b + 1 < levels.len() {
            (levels[b + 1].min_distance - t_b).max(0.0)
        } else {
            left_span
        };
        let hw = (0.5 * cf * left_span)
            .min(0.49 * left_span)
            .min(0.49 * right_span);
        if hw > 1e-6 && d > t_b - hw && d < t_b + hw {
            let blend = ((d - (t_b - hw)) / (2.0 * hw)).clamp(0.0, 1.0);
            return Some(LodSelection::CrossFade {
                from_level: b - 1,
                from_geometry: &levels[b - 1].geometry,
                to_level: b,
                to_geometry: &levels[b].geometry,
                blend,
            });
        }
    }
    Some(LodSelection::Single {
        level: idx,
        geometry: geom,
    })
}

fn evaluate_screen_height(
    levels: &[LodLevel],
    screen_height: f32,
    cross_fade: f32,
) -> Option<LodSelection<'_>> {
    let (idx, geom) = select_at_screen_height(levels, screen_height)?;
    let cf = clamp_unit(cross_fade);
    if cf <= 0.0 || levels.len() < 2 || !screen_height.is_finite() {
        return Some(LodSelection::Single {
            level: idx,
            geometry: geom,
        });
    }
    let h = clamp_screen_height(screen_height);
    let candidates = [idx.checked_sub(0).filter(|&b| b > 0), Some(idx + 1)];
    for b in candidates.into_iter().flatten() {
        if b == 0 || b >= levels.len() {
            continue;
        }
        let t_b = levels[b].threshold.value();
        if !t_b.is_finite() || t_b <= 0.0 {
            continue;
        }
        let prev_t = levels[b - 1].threshold.value();
        let upper_span = if prev_t.is_finite() {
            (prev_t - t_b).max(0.0)
        } else {
            t_b
        };
        let lower_span = if b + 1 < levels.len() {
            (t_b - levels[b + 1].threshold.value()).max(0.0)
        } else {
            t_b
        };
        let hw = (0.5 * cf * t_b)
            .min(0.49 * upper_span)
            .min(0.49 * lower_span);
        if hw > 1e-6 && h > t_b - hw && h < t_b + hw {
            let blend = (((t_b + hw) - h) / (2.0 * hw)).clamp(0.0, 1.0);
            return Some(LodSelection::CrossFade {
                from_level: b - 1,
                from_geometry: &levels[b - 1].geometry,
                to_level: b,
                to_geometry: &levels[b].geometry,
                blend,
            });
        }
    }
    Some(LodSelection::Single {
        level: idx,
        geometry: geom,
    })
}

fn evaluate_for_camera<'a>(
    levels: &'a [LodLevel],
    cross_fade: f32,
    camera: &Camera,
    world: Mat4,
) -> Option<LodSelection<'a>> {
    if levels.is_empty() {
        return None;
    }
    if uses_screen_height(levels) {
        let (world_center, world_radius) = if let Some(aabb) = union_local_aabb(levels) {
            let (local_center, local_radius) = bounding_sphere_of_aabb(aabb);
            let sx = world.x_axis.truncate().length_squared();
            let sy = world.y_axis.truncate().length_squared();
            let sz = world.z_axis.truncate().length_squared();
            let max_scale = sx.max(sy).max(sz).sqrt();
            (
                world.transform_point3(local_center),
                local_radius * max_scale,
            )
        } else {
            (world.w_axis.truncate(), 1.0)
        };
        let screen_h = projected_screen_height(camera, world_center, world_radius);
        evaluate_screen_height(levels, screen_h, cross_fade)
    } else {
        let dist = camera.eye.distance(world.w_axis.truncate());
        evaluate_distance(levels, dist, cross_fade)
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

/// One discrete threshold and [`Geometry`] tier inside a [`Lod`] or [`LodEntry`].
#[derive(Clone, Debug, PartialEq)]
pub struct LodLevel {
    /// Minimum Euclidean camera-to-object distance (`>= 0.0`) at which this tier activates
    /// (when [`Self::threshold`] is [`LodThreshold::Distance`]; `0.0` for screen-height tiers).
    pub min_distance: f32,
    /// Switching criterion ([`LodThreshold::Distance`] by default, or
    /// [`LodThreshold::ScreenHeight`]).
    pub threshold: LodThreshold,
    /// Geometry drawn when this tier is selected.
    pub geometry: Geometry,
}

impl LodLevel {
    /// Creates a distance-based level-of-detail tier, clamping `min_distance` to `>= 0.0`.
    pub fn new(min_distance: f32, geometry: Geometry) -> Self {
        let min_distance = clamp_non_negative(min_distance);
        Self {
            min_distance,
            threshold: LodThreshold::Distance(min_distance),
            geometry,
        }
    }

    /// Creates a level-of-detail tier with an explicit [`LodThreshold`] (distance or projected
    /// screen-height fraction).
    pub fn with_threshold(threshold: LodThreshold, geometry: Geometry) -> Self {
        let threshold = threshold.sanitized();
        let min_distance = match threshold {
            LodThreshold::Distance(d) => d,
            LodThreshold::ScreenHeight(_) => 0.0,
        };
        Self {
            min_distance,
            threshold,
            geometry,
        }
    }
}

/// Three.js-style multi-resolution 3D object (`THREE.LOD` analogue) switching between discrete
/// [`Geometry`] tiers by camera distance or projected screen-space height, with optional
/// IGN-dithered cross-fading.
#[derive(Clone, Debug, PartialEq)]
pub struct Lod {
    /// Optional debug label.
    pub name: String,
    /// Detail tiers sorted ascending by distance or descending by screen height.
    pub levels: Vec<LodLevel>,
    /// Shared surface PBR material across all detail tiers.
    pub material: StandardMaterial,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`crate::WorldOrigin::ZERO`], zero cost when zero).
    pub world_origin: crate::WorldOrigin,
    /// Optional distance deadband (`>= 0.0`, default `0.0`) preventing rapid tier oscillation near
    /// switching thresholds when a previous tier index is tracked.
    pub hysteresis: f32,
    /// Optional relative cross-fade transition band (`0.0..=1.0`, default `0.0` = hard switch).
    ///
    /// When `> 0.0`, objects near a tier boundary draw both adjacent tiers with complementary
    /// interleaved-gradient-noise (IGN) screen-space dithering.
    pub cross_fade: f32,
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
            world_origin: crate::WorldOrigin::ZERO,
            hysteresis: 0.0,
            cross_fade: 0.0,
            cast_shadow: true,
            receive_shadow: true,
            pickable: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
        }
    }

    /// Inserts a distance detail tier at `min_distance` (clamped to `>= 0.0`), keeping
    /// [`Self::levels`] sorted in ascending distance order.
    #[must_use]
    pub fn add_level(mut self, min_distance: f32, geometry: Geometry) -> Self {
        self.push_level(min_distance, geometry);
        self
    }

    /// Builder alias for [`Self::add_level`], inserting a distance detail tier at `min_distance`.
    #[inline]
    #[must_use]
    pub fn with_level(self, min_distance: f32, geometry: Geometry) -> Self {
        self.add_level(min_distance, geometry)
    }

    /// Inserts a detail tier with an explicit [`LodThreshold`] (distance or projected screen
    /// height), maintaining sorted tier order.
    #[must_use]
    pub fn add_level_threshold(mut self, threshold: LodThreshold, geometry: Geometry) -> Self {
        self.push_level_threshold(threshold, geometry);
        self
    }

    /// Builder alias for [`Self::add_level_threshold`].
    #[inline]
    #[must_use]
    pub fn with_level_threshold(self, threshold: LodThreshold, geometry: Geometry) -> Self {
        self.add_level_threshold(threshold, geometry)
    }

    /// Inserts a screen-space coverage detail tier activating when the projected bounding-sphere
    /// height fraction `radius / (distance * tan(fov / 2))` is at or below `max_screen_height`.
    #[inline]
    #[must_use]
    pub fn add_screen_height_level(self, max_screen_height: f32, geometry: Geometry) -> Self {
        self.add_level_threshold(LodThreshold::ScreenHeight(max_screen_height), geometry)
    }

    /// Inserts a distance detail tier in place at `min_distance` (clamped to `>= 0.0`),
    /// maintaining ascending [`LodLevel::min_distance`] order.
    pub fn push_level(&mut self, min_distance: f32, geometry: Geometry) {
        insert_level_sorted(&mut self.levels, min_distance, geometry);
    }

    /// Inserts a detail tier in place with an explicit [`LodThreshold`].
    pub fn push_level_threshold(&mut self, threshold: LodThreshold, geometry: Geometry) {
        insert_level_threshold_sorted(&mut self.levels, threshold, geometry);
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

    /// Sets the relative cross-fade transition band (`0.0..=1.0`, default `0.0` = hard switch).
    #[must_use]
    pub fn with_cross_fade(mut self, cross_fade: f32) -> Self {
        self.cross_fade = clamp_unit(cross_fade);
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

    /// Selects the active `(level_index, &Geometry)` for a projected screen-height fraction.
    pub fn select_level_at_screen_height(&self, screen_height: f32) -> Option<(usize, &Geometry)> {
        select_at_screen_height(&self.levels, screen_height)
    }

    /// Evaluates active tier(s) at Euclidean `distance`, returning [`LodSelection::CrossFade`]
    /// when [`Self::cross_fade`] is `> 0.0` and `distance` lies in a transition band.
    pub fn evaluate_at_distance(&self, distance: f32) -> Option<LodSelection<'_>> {
        evaluate_distance(&self.levels, distance, self.cross_fade)
    }

    /// Evaluates active tier(s) at projected `screen_height` fraction, returning
    /// [`LodSelection::CrossFade`] when [`Self::cross_fade`] is `> 0.0` and `screen_height` lies
    /// in a transition band.
    pub fn evaluate_at_screen_height(&self, screen_height: f32) -> Option<LodSelection<'_>> {
        evaluate_screen_height(&self.levels, screen_height, self.cross_fade)
    }

    /// Evaluates active tier(s) for `camera` and `world` matrix, automatically using
    /// screen-height projection when tiers use [`LodThreshold::ScreenHeight`] or Euclidean
    /// distance otherwise.
    pub fn evaluate(&self, camera: &Camera, world: Mat4) -> Option<LodSelection<'_>> {
        evaluate_for_camera(&self.levels, self.cross_fade, camera, world)
    }

    /// Selects the primary `(level_index, &Geometry)` for `camera` and `world` matrix.
    pub fn select_level_for_camera(
        &self,
        camera: &Camera,
        world: Mat4,
    ) -> Option<(usize, &Geometry)> {
        self.evaluate(camera, world).map(LodSelection::primary)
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
    /// Detail tiers sorted ascending by distance or descending by screen height.
    pub levels: Vec<LodLevel>,
    /// Shared surface PBR material.
    pub material: StandardMaterial,
    /// Optional distance deadband (`>= 0.0`) preventing boundary oscillation.
    pub hysteresis: f32,
    /// Optional relative cross-fade transition band (`0.0..=1.0`, default `0.0` = hard switch).
    pub cross_fade: f32,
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
            cross_fade: lod.cross_fade,
            cast_shadow: lod.cast_shadow,
            receive_shadow: lod.receive_shadow,
            pickable: lod.pickable,
            frustum_culled: lod.frustum_culled,
            reflect_in_mirrors: lod.reflect_in_mirrors,
        }
    }

    /// Inserts an additional distance detail tier in ascending [`LodLevel::min_distance`] order.
    pub fn push_level(&mut self, min_distance: f32, geometry: Geometry) {
        insert_level_sorted(&mut self.levels, min_distance, geometry);
    }

    /// Inserts an additional detail tier with an explicit [`LodThreshold`].
    pub fn push_level_threshold(&mut self, threshold: LodThreshold, geometry: Geometry) {
        insert_level_threshold_sorted(&mut self.levels, threshold, geometry);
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

    /// Selects the active `(level_index, &Geometry)` for a projected screen-height fraction.
    pub fn select_level_at_screen_height(&self, screen_height: f32) -> Option<(usize, &Geometry)> {
        select_at_screen_height(&self.levels, screen_height)
    }

    /// Evaluates active tier(s) at Euclidean `distance`, including cross-fade when enabled.
    pub fn evaluate_at_distance(&self, distance: f32) -> Option<LodSelection<'_>> {
        evaluate_distance(&self.levels, distance, self.cross_fade)
    }

    /// Evaluates active tier(s) at projected `screen_height` fraction, including cross-fade when
    /// enabled.
    pub fn evaluate_at_screen_height(&self, screen_height: f32) -> Option<LodSelection<'_>> {
        evaluate_screen_height(&self.levels, screen_height, self.cross_fade)
    }

    /// Evaluates active tier(s) for `camera` and `world` matrix, automatically using
    /// screen-height projection when tiers use [`LodThreshold::ScreenHeight`] or Euclidean
    /// distance otherwise.
    pub fn evaluate(&self, camera: &Camera, world: Mat4) -> Option<LodSelection<'_>> {
        evaluate_for_camera(&self.levels, self.cross_fade, camera, world)
    }

    /// Selects the primary `(level_index, &Geometry)` for `camera` and `world` matrix.
    pub fn select_level_for_camera(
        &self,
        camera: &Camera,
        world: Mat4,
    ) -> Option<(usize, &Geometry)> {
        self.evaluate(camera, world).map(LodSelection::primary)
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

    #[test]
    fn screen_height_lod_selection_is_fov_independent_and_sorts_descending() {
        let high = SphereGeometry::new(1.0, 32);
        let mid = SphereGeometry::new(1.0, 12);
        let low = BoxGeometry::cube(1.8);

        // Insert out of order to verify descending screen-height sort.
        let lod = Lod::new(StandardMaterial::default())
            .add_screen_height_level(0.08, low.clone())
            .add_screen_height_level(1.0, high.clone())
            .add_screen_height_level(0.25, mid.clone());

        assert_eq!(lod.levels.len(), 3);
        assert_eq!(lod.levels[0].threshold, LodThreshold::ScreenHeight(1.0));
        assert_eq!(lod.levels[1].threshold, LodThreshold::ScreenHeight(0.25));
        assert_eq!(lod.levels[2].threshold, LodThreshold::ScreenHeight(0.08));

        // Direct screen-height thresholds.
        assert_eq!(lod.select_level_at_screen_height(2.0), Some((0, &high)));
        assert_eq!(lod.select_level_at_screen_height(0.30), Some((0, &high)));
        assert_eq!(lod.select_level_at_screen_height(0.25), Some((1, &mid)));
        assert_eq!(lod.select_level_at_screen_height(0.10), Some((1, &mid)));
        assert_eq!(lod.select_level_at_screen_height(0.08), Some((2, &low)));
        assert_eq!(lod.select_level_at_screen_height(0.01), Some((2, &low)));

        // FOV independence: radius / (distance * tan(fov / 2)) must pick identical tiers
        // across narrow (30 deg) and wide (90 deg) cameras when distance scales with 1/tan(fov/2).
        let fov_narrow = 30.0_f32.to_radians();
        let fov_wide = 90.0_f32.to_radians();
        let radius = 1.0_f32;
        let world = Mat4::IDENTITY;
        for target_h in [0.5_f32, 0.20, 0.05] {
            let d_narrow = radius / (target_h * (fov_narrow * 0.5).tan());
            let d_wide = radius / (target_h * (fov_wide * 0.5).tan());
            let cam_narrow = Camera::perspective(
                Vec3::new(0.0, 0.0, d_narrow),
                Vec3::ZERO,
                Vec3::Y,
                fov_narrow,
                16.0 / 9.0,
                0.1,
                500.0,
            );
            let cam_wide = Camera::perspective(
                Vec3::new(0.0, 0.0, d_wide),
                Vec3::ZERO,
                Vec3::Y,
                fov_wide,
                16.0 / 9.0,
                0.1,
                500.0,
            );
            let h_narrow = projected_screen_height(&cam_narrow, Vec3::ZERO, radius);
            let h_wide = projected_screen_height(&cam_wide, Vec3::ZERO, radius);
            assert!((h_narrow - target_h).abs() < 1e-4);
            assert!((h_wide - target_h).abs() < 1e-4);
            assert_eq!(
                lod.select_level_for_camera(&cam_narrow, world),
                lod.select_level_for_camera(&cam_wide, world),
            );
        }

        // Orthographic camera: screen height = radius / half_height.
        let ortho_near =
            Camera::orthographic(Vec3::Z * 10.0, Vec3::ZERO, Vec3::Y, 2.0, 1.0, 0.1, 100.0);
        let ortho_far =
            Camera::orthographic(Vec3::Z * 10.0, Vec3::ZERO, Vec3::Y, 25.0, 1.0, 0.1, 100.0);
        assert_eq!(
            lod.select_level_for_camera(&ortho_near, world),
            Some((0, &high))
        );
        assert_eq!(
            lod.select_level_for_camera(&ortho_far, world),
            Some((2, &low))
        );
    }

    #[test]
    fn distance_and_screen_height_cross_fade_bands_are_symmetric_and_non_overlapping() {
        let high = SphereGeometry::new(1.0, 24);
        let mid = SphereGeometry::new(1.0, 12);
        let low = BoxGeometry::cube(1.5);

        // Distance mode: tiers at [0, 10, 25], cross_fade = 0.2 -> band at 10 is (9, 11).
        let dist_lod = Lod::new(StandardMaterial::default())
            .add_level(0.0, high.clone())
            .add_level(10.0, mid.clone())
            .add_level(25.0, low.clone())
            .with_cross_fade(0.2);

        assert_eq!(
            dist_lod.evaluate_at_distance(8.5),
            Some(LodSelection::Single {
                level: 0,
                geometry: &high,
            })
        );
        match dist_lod.evaluate_at_distance(10.0) {
            Some(LodSelection::CrossFade {
                from_level: 0,
                to_level: 1,
                blend,
                ..
            }) => assert!(
                (blend - 0.5).abs() < 1e-5,
                "expected 0.5 at threshold, got {blend}"
            ),
            other => panic!("expected CrossFade at distance 10.0, got {other:?}"),
        }
        match dist_lod.evaluate_at_distance(9.5) {
            Some(LodSelection::CrossFade {
                from_level: 0,
                to_level: 1,
                blend,
                ..
            }) => assert!((blend - 0.25).abs() < 1e-5),
            other => panic!("expected CrossFade at distance 9.5, got {other:?}"),
        }
        assert_eq!(
            dist_lod.evaluate_at_distance(11.5),
            Some(LodSelection::Single {
                level: 1,
                geometry: &mid,
            })
        );

        // Screen-height mode: tiers at [1.0, 0.3, 0.1], cross_fade = 0.2 -> band at 0.3 is (0.27, 0.33).
        let sh_lod = Lod::new(StandardMaterial::default())
            .add_screen_height_level(1.0, high.clone())
            .add_screen_height_level(0.3, mid.clone())
            .add_screen_height_level(0.1, low.clone())
            .with_cross_fade(0.2);

        assert_eq!(
            sh_lod.evaluate_at_screen_height(0.40),
            Some(LodSelection::Single {
                level: 0,
                geometry: &high,
            })
        );
        match sh_lod.evaluate_at_screen_height(0.30) {
            Some(LodSelection::CrossFade {
                from_level: 0,
                to_level: 1,
                blend,
                ..
            }) => assert!((blend - 0.5).abs() < 1e-5),
            other => panic!("expected CrossFade at screen_height 0.30, got {other:?}"),
        }
        match sh_lod.evaluate_at_screen_height(0.285) {
            Some(LodSelection::CrossFade {
                from_level: 0,
                to_level: 1,
                blend,
                ..
            }) => assert!((blend - 0.75).abs() < 1e-5),
            other => panic!("expected CrossFade at screen_height 0.285, got {other:?}"),
        }
        assert_eq!(
            sh_lod.evaluate_at_screen_height(0.20),
            Some(LodSelection::Single {
                level: 1,
                geometry: &mid,
            })
        );
    }
}
