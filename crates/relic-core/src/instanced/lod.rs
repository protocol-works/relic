//! Per-instance Level-of-Detail ([`LodLevel`], [`LodThreshold`]) support on [`InstancedMesh`].

use crate::geometry::Geometry;
use crate::lod::{LodLevel, LodThreshold};
use crate::raycast::Aabb;

use super::{InstancedMesh, ZERO_AABB, union};

impl InstancedMesh {
    /// Adds a coarser distance LOD tier activating for instances at Euclidean camera distance
    /// `>= min_distance` (clamped to `>= 0.0`).
    ///
    /// The mesh's base [`Self::geometry`] is always tier `0` (closest / highest detail). Extra
    /// tiers are kept sorted ascending by distance so the renderer can bucket visible instances
    /// into per-tier GPU batches automatically.
    #[must_use]
    pub fn with_lod_level(mut self, min_distance: f32, geometry: impl Into<Geometry>) -> Self {
        self.push_lod_level(min_distance, geometry);
        self
    }

    /// Adds a coarser LOD tier with an explicit [`LodThreshold`] (distance or projected
    /// screen-height fraction).
    #[must_use]
    pub fn with_lod_level_threshold(
        mut self,
        threshold: LodThreshold,
        geometry: impl Into<Geometry>,
    ) -> Self {
        self.push_lod_level_threshold(threshold, geometry);
        self
    }

    /// Adds a coarser screen-space coverage LOD tier activating when an instance's projected
    /// bounding-sphere height fraction `radius / (distance * tan(fov / 2))` is at or below
    /// `max_screen_height`.
    #[inline]
    #[must_use]
    pub fn with_screen_height_lod(
        self,
        max_screen_height: f32,
        geometry: impl Into<Geometry>,
    ) -> Self {
        self.with_lod_level_threshold(LodThreshold::ScreenHeight(max_screen_height), geometry)
    }

    /// Inserts a coarser distance LOD tier in place at `min_distance` (clamped to `>= 0.0`),
    /// maintaining ascending distance order.
    pub fn push_lod_level(&mut self, min_distance: f32, geometry: impl Into<Geometry>) {
        self.push_lod_level_threshold(LodThreshold::Distance(min_distance), geometry);
    }

    /// Inserts a coarser LOD tier in place with an explicit [`LodThreshold`].
    pub fn push_lod_level_threshold(
        &mut self,
        threshold: LodThreshold,
        geometry: impl Into<Geometry>,
    ) {
        let level = LodLevel::with_threshold(threshold, geometry.into());
        let idx = match level.threshold {
            LodThreshold::Distance(d) => self
                .lod_levels
                .partition_point(|lvl| lvl.threshold.value() <= d),
            LodThreshold::ScreenHeight(h) => self
                .lod_levels
                .partition_point(|lvl| lvl.threshold.value() >= h),
        };
        self.lod_levels.insert(idx, level);
        self.recompute_geometry_aabb();
        self.version += 1;
        self.drop_index();
    }

    /// Additional coarser LOD tiers beyond the base [`Self::geometry`] (empty by default).
    #[inline]
    pub fn lod_levels(&self) -> &[LodLevel] {
        &self.lod_levels
    }

    /// Removes all extra LOD tiers, returning to single-geometry rendering.
    pub fn clear_lod_levels(&mut self) {
        if self.lod_levels.is_empty() {
            return;
        }
        self.lod_levels.clear();
        self.recompute_geometry_aabb();
        self.version += 1;
        self.drop_index();
    }

    /// Whether the extra LOD tiers use [`LodThreshold::ScreenHeight`] instead of Euclidean
    /// distance.
    #[inline]
    pub fn uses_screen_height_lod(&self) -> bool {
        self.lod_levels
            .iter()
            .any(|lvl| matches!(lvl.threshold, LodThreshold::ScreenHeight(_)))
    }

    /// Total number of LOD tiers including the base geometry (`1 + self.lod_levels().len()`).
    #[inline]
    pub fn lod_tier_count(&self) -> usize {
        1 + self.lod_levels.len()
    }

    /// Geometry for tier `tier` (`0` = base [`Self::geometry`], `1..` = `lod_levels[tier - 1]`).
    #[inline]
    pub fn lod_geometry(&self, tier: usize) -> &Geometry {
        if tier == 0 {
            &self.geometry
        } else {
            self.lod_levels
                .get(tier - 1)
                .map_or(&self.geometry, |lvl| &lvl.geometry)
        }
    }

    /// Selects the active tier index (`0` for base geometry, `1 + i` for `lod_levels[i]`) for an
    /// instance at Euclidean camera `distance`.
    #[inline]
    pub fn select_lod_tier_at_distance(&self, distance: f32) -> usize {
        let d = if distance.is_finite() {
            distance.max(0.0)
        } else {
            0.0
        };
        self.lod_levels
            .iter()
            .enumerate()
            .rfind(|(_, lvl)| lvl.min_distance <= d)
            .map_or(0, |(idx, _)| idx + 1)
    }

    /// Selects the active tier index (`0` for base geometry, `1 + i` for `lod_levels[i]`) for an
    /// instance with projected `screen_height` fraction.
    #[inline]
    pub fn select_lod_tier_at_screen_height(&self, screen_height: f32) -> usize {
        let h = if screen_height.is_nan() {
            0.0
        } else {
            screen_height.max(0.0)
        };
        self.lod_levels
            .iter()
            .enumerate()
            .rfind(|(_, lvl)| h <= lvl.threshold.value())
            .map_or(0, |(idx, _)| idx + 1)
    }

    pub(super) fn recompute_geometry_aabb(&mut self) {
        let mut acc: Option<Aabb> = self.geometry.local_aabb();
        for lvl in &self.lod_levels {
            let Some(aabb) = lvl.geometry.local_aabb() else {
                continue;
            };
            acc = Some(match acc {
                None => aabb,
                Some(cur) => union(cur, aabb),
            });
        }
        self.geometry_aabb = acc.unwrap_or(ZERO_AABB);
    }
}

#[cfg(test)]
mod tests {
    use crate::geometry::{BoxGeometry, SphereGeometry};
    use crate::instanced::InstancedMesh;
    use crate::material::StandardMaterial;

    #[test]
    fn instanced_mesh_lod_levels_sort_and_select_by_distance_and_screen_height() {
        let high = SphereGeometry::new(1.0, 24);
        let mid = SphereGeometry::new(1.0, 10);
        let low = BoxGeometry::cube(1.8);

        let base = InstancedMesh::new(high.clone(), StandardMaterial::default(), 4);
        assert!(base.lod_levels().is_empty());
        assert_eq!(base.lod_tier_count(), 1);
        assert_eq!(base.select_lod_tier_at_distance(100.0), 0);

        let mut dist = base
            .with_lod_level(35.0, low.clone())
            .with_lod_level(12.0, mid.clone());
        assert_eq!(dist.lod_levels().len(), 2);
        assert_eq!(dist.lod_tier_count(), 3);
        assert!((dist.lod_levels()[0].min_distance - 12.0).abs() < 1e-6);
        assert!((dist.lod_levels()[1].min_distance - 35.0).abs() < 1e-6);
        assert_eq!(dist.select_lod_tier_at_distance(0.0), 0);
        assert_eq!(dist.select_lod_tier_at_distance(11.9), 0);
        assert_eq!(dist.select_lod_tier_at_distance(12.0), 1);
        assert_eq!(dist.select_lod_tier_at_distance(34.9), 1);
        assert_eq!(dist.select_lod_tier_at_distance(35.0), 2);
        assert_eq!(dist.lod_geometry(0), &high);
        assert_eq!(dist.lod_geometry(1), &mid);
        assert_eq!(dist.lod_geometry(2), &low);

        let cloned = dist.clone();
        assert_eq!(cloned.lod_levels().len(), 2);

        let v_before = dist.version();
        dist.clear_lod_levels();
        assert!(dist.lod_levels().is_empty());
        assert!(dist.version() > v_before);

        let sh = InstancedMesh::new(high, StandardMaterial::default(), 2)
            .with_screen_height_lod(0.08, low)
            .with_screen_height_lod(0.25, mid);
        assert!(sh.uses_screen_height_lod());
        assert_eq!(sh.select_lod_tier_at_screen_height(0.50), 0);
        assert_eq!(sh.select_lod_tier_at_screen_height(0.25), 1);
        assert_eq!(sh.select_lod_tier_at_screen_height(0.08), 2);
    }
}
