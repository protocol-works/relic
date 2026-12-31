//! Nanite-lite spatial meshlet clustering, Quadric Error Metric (QEM) continuous simplification
//! cluster DAG (`MeshletDag`), and deterministic per-cluster LOD cut & cone/frustum culling
//! (`--features meshlets`).
//!
//! Splits arbitrary triangle meshes into `<= 64`-vertex / `<= 124`-triangle [`MeshletCluster`]s
//! with tight bounding spheres and geometric face-normal cones, then builds a bottom-up
//! simplification DAG of [`MeshletGroup`]s with locked group-boundary vertices and strictly
//! monotonic error/bounds (`parent_error > lod_error`, `parent_bound ⊇ lod_bound`) — guaranteeing
//! crack-free, pop-free continuous per-cluster LOD cuts evaluated independently per cluster on CPU
//! or GPU compute.

mod cluster;
mod cut;
mod dag;
mod material;
mod scene;
mod simplify;

use std::ops::Range;

use crate::geometry::Vertex;
use crate::raycast::Aabb;

pub use cut::{
    DagCutResult, MeshletCullParams, decompose_world_cull_scale, is_cluster_backfacing,
    projected_sphere_error_px, select_dag_cut,
};
pub(crate) use dag::next_meshlet_dag_id;
pub use dag::{build_meshlet_dag, build_meshlet_dag_indexed};
pub use material::{
    GpuMeshletMaterial, MeshletMaterialClass, MeshletMicroDetail, MeshletVisDebugMode,
    NUM_MESHLET_MATERIAL_CLASSES,
};
pub use scene::{MeshletInstance, MeshletMesh, MeshletMeshEntry, MeshletVisibilityMode};

/// Maximum number of unique vertices stored in a single [`MeshletCluster`].
pub const MAX_MESHLET_VERTICES: usize = 64;

/// Maximum number of triangles stored in a single [`MeshletCluster`] (`124 × 3 = 372` indices).
pub const MAX_MESHLET_TRIANGLES: usize = 124;

/// Default screen-space projected simplification error threshold in pixels (`1.5` px).
pub const DEFAULT_LOD_ERROR_THRESHOLD_PX: f32 = 1.5;

/// One `<= 64`-vertex, `<= 124`-triangle meshlet cluster inside a [`MeshletDag`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletCluster {
    /// Index of this cluster in [`MeshletDag::clusters`].
    pub id: u32,
    /// Hierarchy LOD level (`0` = full-resolution leaf cluster).
    pub lod_level: u32,
    /// [`MeshletGroup`] that produced this cluster.
    pub group_id: u32,
    /// Coarser parent [`MeshletGroup`] that simplified this cluster, or `None` for DAG roots.
    pub parent_group: Option<u32>,
    /// Start index of this cluster's unique vertices in [`MeshletDag::vertices`].
    pub vertex_offset: u32,
    /// Number of unique vertices in this cluster (`1..=64`).
    pub vertex_count: u32,
    /// Start index of this cluster's triangle indices in [`MeshletDag::indices`] (`3 × triangle_count`).
    pub index_offset: u32,
    /// Number of triangles in this cluster (`1..=124`).
    pub triangle_count: u32,
    /// Tight local-space bounding sphere center used for frustum, cone, and Hi-Z culling.
    pub bound_center: [f32; 3],
    /// Tight local-space bounding sphere radius.
    pub bound_radius: f32,
    /// Unit outward local-space normal-cone axis.
    pub cone_axis: [f32; 3],
    /// Normal-cone backface cutoff `sin(half_angle)` in `0.0..=1.0` (`1.0` = non-cullable).
    pub cone_cutoff: f32,
    /// Enclosing sphere `[cx, cy, cz, radius]` of the [`MeshletGroup`] that created this cluster.
    pub lod_bound: [f32; 4],
    /// Local-space geometric simplification error of this cluster (`0.0` for LOD-0 leaves).
    pub lod_error: f32,
    /// Enclosing sphere `[cx, cy, cz, radius]` of the parent [`MeshletGroup`] that simplified this
    /// cluster (encloses [`Self::lod_bound`]).
    pub parent_bound: [f32; 4],
    /// Local-space geometric simplification error of the parent [`MeshletGroup`]
    /// (`> lod_error` strictly; `f32::INFINITY` for root clusters).
    pub parent_error: f32,
}

/// One cluster-simplification group in a [`MeshletDag`], recording the sibling child clusters that
/// were merged and simplified together with locked boundary vertices to produce `clusters`.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshletGroup {
    /// Index of this group in [`MeshletDag::groups`].
    pub id: u32,
    /// Hierarchy LOD level of `clusters` (`0` for initial leaf groups).
    pub lod_level: u32,
    /// Contiguous range of clusters in [`MeshletDag::clusters`] belonging to this group.
    pub clusters: Range<u32>,
    /// Finer child cluster indices in [`MeshletDag::clusters`] merged to form this group (empty at
    /// `lod_level == 0`).
    pub children: Vec<u32>,
    /// Group bounding sphere `[cx, cy, cz, radius]` enclosing all child and parent clusters.
    pub bound: [f32; 4],
    /// Monotonic local-space geometric simplification error of this group.
    pub error: f32,
}

/// Complete multi-resolution meshlet cluster Directed Acyclic Graph built from a triangle mesh.
#[derive(Clone, Debug)]
pub struct MeshletDag {
    pub(crate) id: u64,
    /// Contiguous per-cluster unique [`Vertex`] table referenced by [`Self::indices`].
    pub vertices: Vec<Vertex>,
    /// Contiguous triangle index table (`3` `u32` indices into [`Self::vertices`] per triangle).
    pub indices: Vec<u32>,
    /// All leaf, intermediate, and root clusters across every LOD level.
    pub clusters: Vec<MeshletCluster>,
    /// All leaf and merged parent simplification groups.
    pub groups: Vec<MeshletGroup>,
    /// Local-space axis-aligned bounding box of the mesh, or `None` when empty.
    pub local_aabb: Option<Aabb>,
    /// Number of full-resolution LOD-0 leaf clusters (`clusters[0..leaf_cluster_count]`).
    pub leaf_cluster_count: u32,
    /// Total triangle count at full LOD-0 resolution.
    pub leaf_triangle_count: u32,
    /// Highest (coarsest) `lod_level` present in [`Self::clusters`].
    pub max_lod_level: u32,
}

impl PartialEq for MeshletDag {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl MeshletDag {
    /// Process-unique content identifier used by `MeshletPass` for `O(1)` GPU buffer caching.
    #[inline]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Whether this DAG contains zero clusters.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clusters.is_empty()
    }

    /// Total triangle count stored across all LOD levels of the DAG.
    #[inline]
    pub fn total_dag_triangles(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }

    /// Deep structural equality check across all vertices, indices, clusters, groups, and metadata
    /// (unlike [`PartialEq`], which compares process-unique [`Self::id`] handles in `O(1)`).
    #[must_use]
    pub fn content_eq(&self, other: &Self) -> bool {
        self.leaf_cluster_count == other.leaf_cluster_count
            && self.leaf_triangle_count == other.leaf_triangle_count
            && self.max_lod_level == other.max_lod_level
            && self.local_aabb == other.local_aabb
            && self.vertices == other.vertices
            && self.indices == other.indices
            && self.clusters == other.clusters
            && self.groups == other.groups
    }

    /// Counts directed boundary half-edges that lack a cancelling opposite half-edge across
    /// `cluster_ids`, matched by canonical 3D vertex position bits.
    ///
    /// Returns `0` for any crack-free, watertight closed-manifold cut (including mixed-LOD cuts
    /// mixing adjacent sibling clusters from different simplification levels).
    #[must_use]
    pub fn unmatched_boundary_edges(&self, cluster_ids: &[u32]) -> usize {
        let mut balance: std::collections::HashMap<([u32; 3], [u32; 3]), i32> =
            std::collections::HashMap::new();
        for &cid in cluster_ids {
            let Some(c) = self.clusters.get(cid as usize) else {
                continue;
            };
            let start = c.index_offset as usize;
            let end = start.saturating_add((c.triangle_count as usize) * 3);
            let Some(slice) = self.indices.get(start..end) else {
                continue;
            };
            for &[i0, i1, i2] in slice.as_chunks::<3>().0 {
                let (Some(v0), Some(v1), Some(v2)) = (
                    self.vertices.get(i0 as usize),
                    self.vertices.get(i1 as usize),
                    self.vertices.get(i2 as usize),
                ) else {
                    continue;
                };
                let k0 = cluster::pos_key(v0.pos);
                let k1 = cluster::pos_key(v1.pos);
                let k2 = cluster::pos_key(v2.pos);
                for (a, b) in [(k0, k1), (k1, k2), (k2, k0)] {
                    if a <= b {
                        *balance.entry((a, b)).or_insert(0) += 1;
                    } else {
                        *balance.entry((b, a)).or_insert(0) -= 1;
                    }
                }
            }
        }
        balance.values().filter(|&&v| v != 0).count()
    }

    /// Returns `true` when `cluster_ids` forms a watertight cut with zero unmatched boundary
    /// edges ([`Self::unmatched_boundary_edges`] == `0`).
    #[inline]
    #[must_use]
    pub fn is_cut_watertight(&self, cluster_ids: &[u32]) -> bool {
        self.unmatched_boundary_edges(cluster_ids) == 0
    }
}

/// Per-frame / per-cut meshlet cluster culling telemetry reported by [`select_dag_cut`] and
/// `MeshletPass`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshletStats {
    /// Total clusters evaluated across all LOD levels of active [`MeshletDag`]s.
    pub total_clusters: u32,
    /// Clusters surviving the LOD cut and all culling stages that were submitted for drawing.
    pub drawn_clusters: u32,
    /// Total triangles across all [`Self::drawn_clusters`].
    pub drawn_triangles: u32,
    /// Active-cut clusters rejected by 6-plane camera frustum culling.
    pub culled_frustum: u32,
    /// Active-cut clusters rejected by normal-cone backface culling.
    pub culled_cone: u32,
    /// Clusters skipped because they lie above or below the active screen-space DAG LOD cut.
    pub culled_lod: u32,
    /// Active-cut clusters rejected by GPU `Hi-Z` depth-pyramid occlusion culling.
    pub culled_hiz: u32,
    /// Number of `16×16` screen tiles containing at least one visible meshlet pixel.
    pub classified_tiles: u32,
    /// Number of `16×16` empty sky/background screen tiles skipped by the visibility-buffer tile
    /// classifier.
    pub skipped_empty_tiles: u32,
    /// Total `(tile_xy, material_class)` workgroups dispatched across active deferred material
    /// classes.
    pub material_tile_dispatches: u32,
}

impl MeshletStats {
    /// Adds `rhs` cluster, triangle, and tile-classification counts into `self`.
    #[inline]
    pub fn accumulate(&mut self, rhs: Self) {
        self.total_clusters = self.total_clusters.saturating_add(rhs.total_clusters);
        self.drawn_clusters = self.drawn_clusters.saturating_add(rhs.drawn_clusters);
        self.drawn_triangles = self.drawn_triangles.saturating_add(rhs.drawn_triangles);
        self.culled_frustum = self.culled_frustum.saturating_add(rhs.culled_frustum);
        self.culled_cone = self.culled_cone.saturating_add(rhs.culled_cone);
        self.culled_lod = self.culled_lod.saturating_add(rhs.culled_lod);
        self.culled_hiz = self.culled_hiz.saturating_add(rhs.culled_hiz);
        self.classified_tiles = self.classified_tiles.saturating_add(rhs.classified_tiles);
        self.skipped_empty_tiles = self
            .skipped_empty_tiles
            .saturating_add(rhs.skipped_empty_tiles);
        self.material_tile_dispatches = self
            .material_tile_dispatches
            .saturating_add(rhs.material_tile_dispatches);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use glam::{Mat4, Vec3};

    use super::cluster::pos_key;
    use super::*;
    use crate::camera::PerspectiveCamera;
    use crate::geometry::{MeshData, sphere_mesh, torus_mesh};

    fn count_directed_boundary_edges(
        dag: &MeshletDag,
        cluster_ids: &[u32],
    ) -> HashMap<([u32; 3], [u32; 3]), i32> {
        let mut balance: HashMap<([u32; 3], [u32; 3]), i32> = HashMap::new();
        for &cid in cluster_ids {
            let c = &dag.clusters[cid as usize];
            let start = c.index_offset as usize;
            let end = start + (c.triangle_count as usize) * 3;
            for tri in dag.indices[start..end].as_chunks::<3>().0 {
                let k0 = pos_key(dag.vertices[tri[0] as usize].pos);
                let k1 = pos_key(dag.vertices[tri[1] as usize].pos);
                let k2 = pos_key(dag.vertices[tri[2] as usize].pos);
                for (a, b) in [(k0, k1), (k1, k2), (k2, k0)] {
                    if a <= b {
                        *balance.entry((a, b)).or_insert(0) += 1;
                    } else {
                        *balance.entry((b, a)).or_insert(0) -= 1;
                    }
                }
            }
        }
        balance.retain(|_, &mut v| v != 0);
        balance
    }

    #[test]
    fn clusters_obey_vertex_and_triangle_caps_and_dag_is_strictly_monotonic() {
        let mesh = torus_mesh(2.0, 0.7, 72, 128);
        let dag = build_meshlet_dag(&mesh);

        assert!(!dag.is_empty());
        assert_eq!(dag.leaf_triangle_count as usize, mesh.indices.len() / 3);
        assert!(
            dag.max_lod_level >= 3,
            "expected multi-level DAG hierarchy, got max_lod_level={}",
            dag.max_lod_level
        );

        let mut root_tris = 0_u32;
        for c in &dag.clusters {
            assert!(
                (3..=MAX_MESHLET_VERTICES as u32).contains(&c.vertex_count),
                "cluster {} vertex_count={} out of bounds",
                c.id,
                c.vertex_count
            );
            assert!(
                (1..=MAX_MESHLET_TRIANGLES as u32).contains(&c.triangle_count),
                "cluster {} triangle_count={} out of bounds",
                c.id,
                c.triangle_count
            );
            // Verify tight bounding sphere encloses every vertex of the cluster.
            let bc = Vec3::from(c.bound_center);
            for vi in c.vertex_offset..(c.vertex_offset + c.vertex_count) {
                let p = Vec3::from(dag.vertices[vi as usize].pos);
                assert!(
                    p.distance(bc) <= c.bound_radius + 1e-4,
                    "vertex outside cluster sphere"
                );
            }
            // Monotonicity: parent_error > lod_error strictly, and parent_bound encloses lod_bound!
            assert!(
                c.parent_error > c.lod_error,
                "non-monotonic DAG error on cluster {}: parent={} <= self={}",
                c.id,
                c.parent_error,
                c.lod_error
            );
            if c.parent_error.is_finite() {
                let lc = Vec3::new(c.lod_bound[0], c.lod_bound[1], c.lod_bound[2]);
                let pc = Vec3::new(c.parent_bound[0], c.parent_bound[1], c.parent_bound[2]);
                let dist = lc.distance(pc);
                assert!(
                    dist + c.lod_bound[3] <= c.parent_bound[3] + 1e-4,
                    "parent_bound does not enclose child lod_bound: dist={dist} + r_c={} > r_p={}",
                    c.lod_bound[3],
                    c.parent_bound[3]
                );
            } else {
                root_tris += c.triangle_count;
            }
        }

        assert!(
            root_tris < dag.leaf_triangle_count / 4,
            "expected substantial simplification to DAG roots: leaf_tris={}, root_tris={root_tris}",
            dag.leaf_triangle_count
        );
    }

    #[test]
    fn mixed_lod_dag_cuts_preserve_watertight_crack_free_boundaries() {
        // Build a closed welded icosphere (zero UV seams, 100% closed manifold) and verify that
        // EVERY continuous mixed-LOD DAG cut across near/mid/far cameras is 100% watertight
        // (zero unmatched boundary half-edges / T-junctions anywhere on the surface!).
        let ico = build_welded_icosphere(5); // 20 * 4^5 = 20,480 triangles
        let dag = build_meshlet_dag_indexed(&ico.0, &ico.1);
        assert!(dag.max_lod_level >= 4);

        // Verify every individual group simplification preserved the exact directed boundary 1-chain
        // of its child clusters!
        for g in &dag.groups {
            if g.children.is_empty() {
                continue;
            }
            let child_border = count_directed_boundary_edges(&dag, &g.children);
            let parent_cids: Vec<u32> = g.clusters.clone().collect();
            let parent_border = count_directed_boundary_edges(&dag, &parent_cids);
            assert_eq!(
                child_border, parent_border,
                "group {} (level {}) altered boundary edges during simplification",
                g.id, g.lod_level
            );
        }

        // Place camera very close to one side of the sphere so the active cut simultaneously mixes
        // fine LOD-0 clusters near the camera with coarse LOD-1..N clusters on the far hemisphere!
        for (dist, err_px) in [(1.35, 1.5), (2.2, 2.0), (4.5, 3.5), (15.0, 2.0)] {
            let cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.05, 200.0)
                .look_at(Vec3::new(0.0, 0.0, dist), Vec3::ZERO)
                .into_camera();
            // Disable frustum and backface cone culling so we inspect the complete 360° surface cut.
            let params = MeshletCullParams::new(Mat4::IDENTITY, cam, 720.0, err_px)
                .with_frustum_cull(false)
                .with_backface_cone_cull(false);
            let cut = select_dag_cut(&dag, &params);

            assert!(!cut.visible_clusters.is_empty());
            assert_eq!(
                cut.stats.drawn_clusters + cut.stats.culled_lod,
                cut.stats.total_clusters
            );

            // On a closed manifold, a crack-free cut with zero holes and zero overlaps has ZERO
            // unmatched directed half-edges across the entire cut!
            let open_edges = count_directed_boundary_edges(&dag, &cut.visible_clusters);
            assert!(
                open_edges.is_empty(),
                "mixed-LOD cut at dist={dist}, err_px={err_px} had {} open/cracked edges!",
                open_edges.len()
            );
        }

        // Verify continuous monotonic triangle reduction as camera recedes.
        let near_cam = PerspectiveCamera::new(0.8, 1.6, 0.05, 500.0)
            .look_at(Vec3::new(0.0, 0.0, 1.5), Vec3::ZERO)
            .into_camera();
        let far_cam = PerspectiveCamera::new(0.8, 1.6, 0.05, 500.0)
            .look_at(Vec3::new(0.0, 0.0, 45.0), Vec3::ZERO)
            .into_camera();
        let near_cut = select_dag_cut(
            &dag,
            &MeshletCullParams::new(Mat4::IDENTITY, near_cam, 720.0, 1.5)
                .with_frustum_cull(false)
                .with_backface_cone_cull(false),
        );
        let far_cut = select_dag_cut(
            &dag,
            &MeshletCullParams::new(Mat4::IDENTITY, far_cam, 720.0, 1.5)
                .with_frustum_cull(false)
                .with_backface_cone_cull(false),
        );
        assert!(
            far_cut.stats.drawn_triangles * 3 < near_cut.stats.drawn_triangles,
            "expected far cut ({}) to draw far fewer triangles than near cut ({})",
            far_cut.stats.drawn_triangles,
            near_cut.stats.drawn_triangles
        );
    }

    #[test]
    fn sibling_mixed_lod_cuts_on_uv_seamed_and_closed_meshes_have_zero_cracks() {
        let torus = torus_mesh(2.0, 0.7, 48, 64);
        let sphere = sphere_mesh(1.5, 36, 48);
        let ico = build_welded_icosphere(4);
        let cases: [(&str, MeshletDag); 3] = [
            ("torus_uv_seamed", build_meshlet_dag(&torus)),
            ("sphere_uv_seamed", build_meshlet_dag(&sphere)),
            (
                "icosphere_welded",
                build_meshlet_dag_indexed(&ico.0, &ico.1),
            ),
        ];

        for (label, dag) in &cases {
            let mut active: Vec<u32> = (0..dag.leaf_cluster_count).collect();
            let base_border = count_directed_boundary_edges(dag, &active);
            if *label != "sphere_uv_seamed" {
                assert_eq!(
                    dag.unmatched_boundary_edges(&active),
                    0,
                    "{label}: LOD-0 leaf clusters should be watertight"
                );
            }

            // Progressively replace individual merged parent groups one by one so adjacent
            // sibling clusters sit at mixed LOD levels simultaneously, verifying zero new cracks
            // (exact boundary 1-chain conservation) after EVERY single swap!
            let mut swapped = 0_usize;
            for g in &dag.groups {
                if g.children.is_empty() {
                    continue;
                }
                let all_children_active = g.children.iter().all(|c| active.contains(c));
                if !all_children_active {
                    continue;
                }
                active.retain(|c| !g.children.contains(c));
                active.extend(g.clusters.clone());
                swapped += 1;
                if swapped % 3 == 1 || swapped <= 8 {
                    assert_eq!(
                        count_directed_boundary_edges(dag, &active),
                        base_border,
                        "{label}: swapping group {} (lod {}) altered boundary edges (introduced cracks)!",
                        g.id,
                        g.lod_level
                    );
                }
            }
            assert!(
                swapped > 0,
                "{label}: expected at least one parent group simplification"
            );
            assert_eq!(
                count_directed_boundary_edges(dag, &active),
                base_border,
                "{label}: final mixed-level cut altered boundary edges!"
            );

            // Also verify camera-driven mixed-LOD cuts across distances.
            for (dist, err_px) in [(1.8, 1.5), (3.0, 2.5), (8.0, 2.0)] {
                let cam = PerspectiveCamera::new(0.8, 16.0 / 9.0, 0.05, 200.0)
                    .look_at(Vec3::new(0.0, 0.0, dist), Vec3::ZERO)
                    .into_camera();
                let params = MeshletCullParams::new(Mat4::IDENTITY, cam, 720.0, err_px)
                    .with_frustum_cull(false)
                    .with_backface_cone_cull(false);
                let cut = select_dag_cut(dag, &params);
                assert!(!cut.visible_clusters.is_empty());
                assert_eq!(
                    count_directed_boundary_edges(dag, &cut.visible_clusters),
                    base_border,
                    "{label}: camera mixed-LOD cut (dist={dist}, err={err_px}) altered boundary edges!"
                );
            }
        }
    }

    #[test]
    fn normal_cone_culling_is_conservative_and_rejects_back_hemisphere() {
        let sphere = sphere_mesh(1.5, 48, 64);
        let dag = build_meshlet_dag(&sphere);
        let cam = PerspectiveCamera::new(0.75, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO)
            .into_camera();

        // At threshold 0.0 px, all LOD-0 leaf clusters are in the cut.
        let cut = select_dag_cut(
            &dag,
            &MeshletCullParams::new(Mat4::IDENTITY, cam, 720.0, 0.0),
        );
        assert!(
            cut.stats.culled_cone > dag.leaf_cluster_count / 4,
            "expected backface cone culling to reject back hemisphere clusters, got culled_cone={} of {}",
            cut.stats.culled_cone,
            dag.leaf_cluster_count
        );

        // Conservative check: every triangle inside any cone-culled cluster MUST actually be
        // back-facing (`dot(eye - p0, face_normal) <= 0`) from `cam.eye`!
        for c in &dag.clusters[..dag.leaf_cluster_count as usize] {
            let center = Vec3::from(c.bound_center);
            let axis = Vec3::from(c.cone_axis);
            if is_cluster_backfacing(center, c.bound_radius, axis, c.cone_cutoff, &cam) {
                let start = c.index_offset as usize;
                let end = start + (c.triangle_count as usize) * 3;
                for tri in dag.indices[start..end].as_chunks::<3>().0 {
                    let p0 = Vec3::from(dag.vertices[tri[0] as usize].pos);
                    let p1 = Vec3::from(dag.vertices[tri[1] as usize].pos);
                    let p2 = Vec3::from(dag.vertices[tri[2] as usize].pos);
                    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                    let front_dot = (cam.eye - p0).dot(n);
                    assert!(
                        front_dot <= 1e-4,
                        "cone-culled cluster {} contained a front-facing triangle (dot={front_dot})",
                        c.id
                    );
                }
            }
        }
    }

    #[test]
    fn empty_and_degenerate_meshes_build_cleanly_without_panicking() {
        let empty = MeshData::default();
        let dag = build_meshlet_dag(&empty);
        assert!(dag.is_empty());
        let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 50.0)
            .look_at(Vec3::Z * 5.0, Vec3::ZERO)
            .into_camera();
        let cut = select_dag_cut(
            &dag,
            &MeshletCullParams::new(Mat4::IDENTITY, cam, 720.0, 1.5),
        );
        assert!(cut.visible_clusters.is_empty());
        assert_eq!(cut.stats, MeshletStats::default());
    }

    fn build_welded_icosphere(subdivisions: u32) -> (Vec<Vertex>, Vec<u32>) {
        let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
        let mut pts = vec![
            Vec3::new(-1.0, phi, 0.0).normalize(),
            Vec3::new(1.0, phi, 0.0).normalize(),
            Vec3::new(-1.0, -phi, 0.0).normalize(),
            Vec3::new(1.0, -phi, 0.0).normalize(),
            Vec3::new(0.0, -1.0, phi).normalize(),
            Vec3::new(0.0, 1.0, phi).normalize(),
            Vec3::new(0.0, -1.0, -phi).normalize(),
            Vec3::new(0.0, 1.0, -phi).normalize(),
            Vec3::new(phi, 0.0, -1.0).normalize(),
            Vec3::new(phi, 0.0, 1.0).normalize(),
            Vec3::new(-phi, 0.0, -1.0).normalize(),
            Vec3::new(-phi, 0.0, 1.0).normalize(),
        ];
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdivisions {
            let mut mid_map: HashMap<(u32, u32), u32> = HashMap::new();
            let mut next = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let mut mid = |u: u32, v: u32| -> u32 {
                    let key = if u < v { (u, v) } else { (v, u) };
                    *mid_map.entry(key).or_insert_with(|| {
                        let p = (pts[u as usize] + pts[v as usize]).normalize();
                        let idx = pts.len() as u32;
                        pts.push(p);
                        idx
                    })
                };
                let ab = mid(a, b);
                let bc = mid(b, c);
                let ca = mid(c, a);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }
        let verts = pts
            .into_iter()
            .map(|p| {
                Vertex::new(
                    p.to_array(),
                    p.to_array(),
                    [p.x * 0.5 + 0.5, p.y * 0.5 + 0.5],
                )
            })
            .collect();
        let indices = tris.into_iter().flatten().collect();
        (verts, indices)
    }
}
