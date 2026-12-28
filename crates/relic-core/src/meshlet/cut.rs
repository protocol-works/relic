//! Deterministic CPU per-cluster DAG cut, screen-space error projection, frustum culling, and
//! normal-cone backface culling ([`select_dag_cut`]).
//!
//! Shares the exact same mathematical predicates as the WGSL compute cluster culler in
//! `relic-render`, guaranteeing 1:1 CPU/GPU cut parity.

use glam::{Mat4, Vec3};

use crate::camera::{Camera, Projection};
use crate::cull::Frustum;

use super::{MeshletCluster, MeshletDag, MeshletStats};

/// Parameters controlling a deterministic per-cluster DAG cut and cluster cull pass.
#[derive(Clone, Copy, Debug)]
pub struct MeshletCullParams {
    /// Local-to-world transform matrix of the [`super::MeshletMesh`].
    pub world: Mat4,
    /// Camera used for LOD cut, frustum culling, and normal-cone backface culling.
    pub camera: Camera,
    /// Viewport height in pixels used to project world-space simplification error into pixels.
    pub viewport_height: f32,
    /// Maximum allowed projected simplification error in pixels (`>= 0.0`).
    pub lod_error_threshold_px: f32,
    /// Whether 6-plane view-frustum culling is enabled.
    pub frustum_cull: bool,
    /// Whether normal-cone backface culling is enabled (disable for double-sided materials).
    pub backface_cone_cull: bool,
}

impl MeshletCullParams {
    /// Builds default culling parameters (frustum + backface cone culling enabled) for `camera` at
    /// `viewport_height` and `lod_error_threshold_px`.
    pub fn new(
        world: Mat4,
        camera: Camera,
        viewport_height: f32,
        lod_error_threshold_px: f32,
    ) -> Self {
        Self {
            world,
            camera,
            viewport_height: if viewport_height.is_finite() {
                viewport_height.max(1.0)
            } else {
                720.0
            },
            lod_error_threshold_px: if lod_error_threshold_px.is_finite() {
                lod_error_threshold_px.max(0.0)
            } else {
                super::DEFAULT_LOD_ERROR_THRESHOLD_PX
            },
            frustum_cull: true,
            backface_cone_cull: true,
        }
    }

    /// Enables or disables 6-plane camera frustum culling.
    #[must_use]
    pub const fn with_frustum_cull(mut self, enabled: bool) -> Self {
        self.frustum_cull = enabled;
        self
    }

    /// Enables or disables normal-cone backface culling.
    #[must_use]
    pub const fn with_backface_cone_cull(mut self, enabled: bool) -> Self {
        self.backface_cone_cull = enabled;
        self
    }
}

/// Output of [`select_dag_cut`]: visible cluster indices in the [`MeshletDag`] plus exact per-stage
/// culling telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagCutResult {
    /// Indices into [`MeshletDag::clusters`] that survived the LOD cut, frustum, and cone tests.
    pub visible_clusters: Vec<u32>,
    /// Detailed cluster and triangle telemetry.
    pub stats: MeshletStats,
}

/// Projects a world-space simplification `world_error` enclosed in `(world_center, world_radius)`
/// into screen-space pixels for `camera` and `viewport_height`.
///
/// Mirrors the WGSL `projected_error_px` function bit-for-bit:
/// * `world_error <= 0.0` always projects to `0.0` (leaf LOD-0 clusters).
/// * `!world_error.is_finite()` (`f32::INFINITY` on root clusters) always projects to
///   `f32::INFINITY`.
#[inline]
pub fn projected_sphere_error_px(
    world_center: Vec3,
    world_radius: f32,
    world_error: f32,
    camera: &Camera,
    viewport_height: f32,
) -> f32 {
    if world_error <= 0.0 {
        return 0.0;
    }
    if !world_error.is_finite() {
        return f32::INFINITY;
    }
    let vh = viewport_height.max(1.0);
    let proj_scale = 0.5 * vh * camera.proj_matrix().y_axis.y.abs().max(1e-5);
    match camera.projection {
        Projection::Perspective { near, .. } | Projection::AsymmetricPerspective { near, .. } => {
            let dist = camera.eye.distance(world_center) - world_radius.max(0.0);
            let safe_near = near.max(1e-4);
            if dist <= safe_near {
                return f32::INFINITY;
            }
            (world_error * proj_scale) / dist
        }
        Projection::Orthographic { .. } => world_error * proj_scale,
    }
}

/// Conservative geometric normal-cone backface test in world space (`FrontFace::Ccw`,
/// `CullMode::Back`).
///
/// Returns `true` **only** when every triangle in the cluster's bounding sphere
/// `(world_center, world_radius)` with face normal inside `(world_cone_axis, cone_cutoff)` is
/// guaranteed to face strictly away from `camera`.
#[inline]
pub fn is_cluster_backfacing(
    world_center: Vec3,
    world_radius: f32,
    world_cone_axis: Vec3,
    cone_cutoff: f32,
    camera: &Camera,
) -> bool {
    if cone_cutoff >= 1.0 {
        return false;
    }
    let Some(axis) = world_cone_axis.try_normalize() else {
        return false;
    };
    let cutoff = cone_cutoff.clamp(0.0, 1.0);
    match camera.projection {
        Projection::Perspective { .. } | Projection::AsymmetricPerspective { .. } => {
            let to_center = world_center - camera.eye;
            let dist = to_center.length();
            let r = world_radius.max(0.0);
            if dist <= r {
                return false;
            }
            to_center.dot(axis) > dist * cutoff + r
        }
        Projection::Orthographic { .. } => {
            let fwd = camera.forward();
            fwd.dot(axis) > cutoff
        }
    }
}

/// Decomposes linear scale factors `(max_scale, uniform_cone_ok, flip_winding)` from `world`.
#[inline]
pub fn decompose_world_cull_scale(world: Mat4) -> (f32, bool, bool) {
    let c0 = world.x_axis.truncate();
    let c1 = world.y_axis.truncate();
    let c2 = world.z_axis.truncate();
    let l0 = c0.length_squared();
    let l1 = c1.length_squared();
    let l2 = c2.length_squared();
    let max_sq = l0.max(l1).max(l2);
    let min_sq = l0.min(l1).min(l2);
    let max_scale = if max_sq.is_finite() && max_sq > 0.0 {
        max_sq.sqrt()
    } else {
        0.0
    };
    let det = c0.dot(c1.cross(c2));
    // Backface cone culling stays active under uniform positive scaling (`max/min <= 1.002`).
    let uniform_positive = det > 0.0 && min_sq > 1e-18 && max_sq <= min_sq * 1.004;
    (max_scale, uniform_positive, det < 0.0)
}

/// Evaluates the deterministic per-cluster continuous DAG cut, 6-plane frustum test, and
/// normal-cone backface test on the CPU.
pub fn select_dag_cut(dag: &MeshletDag, params: &MeshletCullParams) -> DagCutResult {
    let total_clusters = dag.clusters.len() as u32;
    if total_clusters == 0 {
        return DagCutResult::default();
    }

    let (max_scale, uniform_positive_scale, _) = decompose_world_cull_scale(params.world);
    if max_scale <= 0.0 {
        return DagCutResult {
            visible_clusters: Vec::new(),
            stats: MeshletStats {
                total_clusters,
                culled_frustum: total_clusters,
                ..MeshletStats::default()
            },
        };
    }

    let frustum = Frustum::from_camera(&params.camera);
    let threshold_px = if params.lod_error_threshold_px.is_finite() {
        params.lod_error_threshold_px.max(0.0)
    } else {
        super::DEFAULT_LOD_ERROR_THRESHOLD_PX
    };
    let vh = if params.viewport_height.is_finite() {
        params.viewport_height.max(1.0)
    } else {
        720.0
    };
    let cone_cull = params.backface_cone_cull && uniform_positive_scale;

    let mut visible_clusters = Vec::with_capacity(dag.leaf_cluster_count as usize);
    let mut stats = MeshletStats {
        total_clusters,
        ..MeshletStats::default()
    };

    for (idx, cluster) in dag.clusters.iter().enumerate() {
        if !is_cluster_in_dag_cut(
            cluster,
            params.world,
            max_scale,
            &params.camera,
            vh,
            threshold_px,
        ) {
            stats.culled_lod += 1;
            continue;
        }

        let world_center = params
            .world
            .transform_point3(Vec3::from(cluster.bound_center));
        let world_radius = cluster.bound_radius * max_scale;

        if params.frustum_cull && !frustum.intersects_sphere(world_center, world_radius) {
            stats.culled_frustum += 1;
            continue;
        }

        if cone_cull {
            let world_axis = params
                .world
                .transform_vector3(Vec3::from(cluster.cone_axis));
            if is_cluster_backfacing(
                world_center,
                world_radius,
                world_axis,
                cluster.cone_cutoff,
                &params.camera,
            ) {
                stats.culled_cone += 1;
                continue;
            }
        }

        visible_clusters.push(idx as u32);
        stats.drawn_clusters += 1;
        stats.drawn_triangles += cluster.triangle_count;
    }

    DagCutResult {
        visible_clusters,
        stats,
    }
}

#[inline]
fn is_cluster_in_dag_cut(
    cluster: &MeshletCluster,
    world: Mat4,
    max_scale: f32,
    camera: &Camera,
    viewport_height: f32,
    threshold_px: f32,
) -> bool {
    let self_center = world.transform_point3(Vec3::new(
        cluster.lod_bound[0],
        cluster.lod_bound[1],
        cluster.lod_bound[2],
    ));
    let self_radius = cluster.lod_bound[3] * max_scale;
    let self_err = if cluster.lod_error.is_finite() {
        cluster.lod_error * max_scale
    } else {
        f32::INFINITY
    };
    let self_px =
        projected_sphere_error_px(self_center, self_radius, self_err, camera, viewport_height);
    if self_px > threshold_px {
        return false;
    }

    if !cluster.parent_error.is_finite() {
        return true;
    }
    let parent_center = world.transform_point3(Vec3::new(
        cluster.parent_bound[0],
        cluster.parent_bound[1],
        cluster.parent_bound[2],
    ));
    let parent_radius = cluster.parent_bound[3] * max_scale;
    let parent_err = cluster.parent_error * max_scale;
    let parent_px = projected_sphere_error_px(
        parent_center,
        parent_radius,
        parent_err,
        camera,
        viewport_height,
    );
    parent_px > threshold_px
}
