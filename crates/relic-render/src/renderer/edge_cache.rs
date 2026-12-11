//! Wireframe edge lists, cached per geometry so a wireframe mesh is not re-walked every frame.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;
use relic_core::{Geometry, MeshData};

use super::{GeoKey, base_mesh};

/// Unique edges of one geometry, tagged with the frame they were last drawn in.
#[derive(Debug)]
struct Edges {
    segments: Arc<[[Vec3; 2]]>,
    /// The custom mesh the edges were read from. [`GeoKey::Custom`] is the mesh's address, so
    /// the mesh has to outlive the entry: once freed, a different mesh allocated at the same
    /// address would be drawn with these edges.
    source: Option<Arc<MeshData>>,
    last_used: u64,
}

/// Cache of [`MeshData::unique_edges`] keyed by [`GeoKey`].
#[derive(Debug, Default)]
pub(super) struct EdgeCache {
    entries: HashMap<GeoKey, Edges>,
}

impl EdgeCache {
    /// The edges of `geometry`, computed on first use and marked as drawn in `frame`.
    pub(super) fn edges(
        &mut self,
        key: GeoKey,
        geometry: &Geometry,
        frame: u64,
    ) -> Arc<[[Vec3; 2]]> {
        let entry = self.entries.entry(key).or_insert_with(|| {
            let mesh = base_mesh(geometry);
            Edges {
                segments: Arc::from(mesh.unique_edges()),
                source: matches!(geometry, Geometry::Custom(_)).then_some(mesh),
                last_used: frame,
            }
        });
        entry.last_used = frame;
        Arc::clone(&entry.segments)
    }

    /// Drops every entry whose last-drawn frame fails `fresh`, and every custom mesh nothing but
    /// the cache still holds: its key cannot be asked for again, so keeping it would only pin the
    /// mesh. A scene that rebuilds a wireframe mesh every frame therefore holds one mesh here,
    /// not one per frame of the eviction horizon.
    pub(super) fn retain_fresh(&mut self, fresh: impl Fn(u64) -> bool) {
        self.entries.retain(|_, edges| {
            let orphaned = edges
                .source
                .as_ref()
                .is_some_and(|mesh| Arc::strong_count(mesh) == 1);
            fresh(edges.last_used) && !orphaned
        });
    }
}

#[cfg(test)]
mod tests {
    use relic_core::Vertex;

    use super::*;

    /// A fan of `triangles` triangles around the origin: `2 * triangles + 1` unique edges.
    fn fan(triangles: u16) -> Arc<MeshData> {
        let vertex = |x: f32, y: f32| Vertex {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        };
        let mut vertices = vec![vertex(0.0, 0.0)];
        let mut indices = Vec::new();
        for i in 0..=triangles {
            let angle = f32::from(i) / f32::from(triangles + 1) * std::f32::consts::PI;
            vertices.push(vertex(angle.cos(), angle.sin()));
            if i > 0 {
                indices.extend([0, i, i + 1]);
            }
        }
        Arc::new(MeshData::new(vertices, indices))
    }

    #[test]
    fn a_cached_custom_mesh_outlives_the_scene_that_dropped_it() {
        let mut cache = EdgeCache::default();
        let mesh = fan(3);
        let alive = Arc::downgrade(&mesh);
        let geometry = Geometry::Custom(mesh);
        cache.edges(GeoKey::of(&geometry), &geometry, 0);

        // The scene replaces its geometry. The address the key was made from must stay taken
        // for as long as the entry can be hit. This is the deterministic check of the fix; the
        // replacement test below depends on the allocator reusing an address.
        drop(geometry);
        assert!(alive.upgrade().is_some());

        cache.retain_fresh(|_| false);
        assert!(alive.upgrade().is_none(), "eviction releases the mesh");
    }

    #[test]
    fn eviction_keeps_what_was_drawn_recently_and_drops_the_rest() {
        let mut cache = EdgeCache::default();
        let (drawn, idle) = (fan(3), fan(4));
        let drawn_geometry = Geometry::Custom(Arc::clone(&drawn));
        let idle_geometry = Geometry::Custom(Arc::clone(&idle));
        let first = cache.edges(GeoKey::of(&drawn_geometry), &drawn_geometry, 0);
        cache.edges(GeoKey::of(&idle_geometry), &idle_geometry, 0);

        // Only one of the two is drawn again before the horizon passes.
        let hit = cache.edges(GeoKey::of(&drawn_geometry), &drawn_geometry, 10);
        assert!(Arc::ptr_eq(&first, &hit));
        cache.retain_fresh(|last_used| last_used >= 5);

        let after = cache.edges(GeoKey::of(&drawn_geometry), &drawn_geometry, 11);
        assert!(
            Arc::ptr_eq(&first, &after),
            "a mesh drawn again is not re-walked"
        );
        // The scene's handle plus `idle` itself; the cache let go of its own.
        assert_eq!(Arc::strong_count(&idle), 2, "an idle mesh is released");
        assert_eq!(cache.entries.len(), 1);
    }

    #[test]
    fn a_mesh_the_scene_dropped_is_released_at_the_next_eviction_pass() {
        let mut cache = EdgeCache::default();
        let kept = Geometry::Custom(fan(3));
        let dropped = fan(4);
        let alive = Arc::downgrade(&dropped);
        let dropped = Geometry::Custom(dropped);
        let first = cache.edges(GeoKey::of(&kept), &kept, 0);
        cache.edges(GeoKey::of(&dropped), &dropped, 0);
        drop(dropped);

        // Both were drawn this frame, so neither is stale; only the one nobody can ask for
        // again goes.
        cache.retain_fresh(|_| true);
        assert!(alive.upgrade().is_none());
        assert!(Arc::ptr_eq(
            &first,
            &cache.edges(GeoKey::of(&kept), &kept, 1)
        ));
        assert_eq!(cache.entries.len(), 1);
    }

    #[test]
    fn a_replaced_custom_mesh_is_never_drawn_with_its_predecessors_edges() {
        let mut cache = EdgeCache::default();
        for frame in 0..64 {
            // Each mesh is dropped before the next is allocated, as when a scene swaps
            // `MeshEntry::geometry` in place, so the allocator is free to reuse the address.
            let triangles = 2 + (frame % 5) as u16;
            let geometry = Geometry::Custom(fan(triangles));
            let edges = cache.edges(GeoKey::of(&geometry), &geometry, frame);
            assert_eq!(edges.len(), 2 * usize::from(triangles) + 1, "frame {frame}");
            // The renderer's end-of-frame pass, with nothing stale yet.
            cache.retain_fresh(|_| true);
            assert!(
                cache.entries.len() <= 1,
                "frame {frame}: replaced meshes pile up"
            );
        }
    }

    #[test]
    fn parametric_geometry_shares_one_entry_and_keeps_no_mesh_alive() {
        let mut cache = EdgeCache::default();
        let torus = Geometry::Torus {
            radius: 1.0,
            tube: 0.3,
            radial_segments: 8,
            tubular_segments: 12,
        };
        let first = cache.edges(GeoKey::of(&torus), &torus, 0);
        // No mesh to be orphaned: the end-of-frame pass must leave the entry alone.
        cache.retain_fresh(|_| true);
        let again = cache.edges(GeoKey::of(&torus.clone()), &torus, 1);
        assert!(Arc::ptr_eq(&first, &again));
        assert!(cache.entries.values().all(|edges| edges.source.is_none()));
    }
}
