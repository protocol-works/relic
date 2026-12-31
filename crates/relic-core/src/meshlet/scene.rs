//! [`MeshletMesh`] scene builder and [`MeshletMeshEntry`] stored on [`crate::Scene`].

use std::sync::Arc;

use glam::{Quat, Vec3};

use crate::camera::Camera;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::cull::transform_aabb;
use crate::material::StandardMaterial;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};

use super::{DEFAULT_LOD_ERROR_THRESHOLD_PX, GpuMeshletMaterial, MeshletDag, MeshletVisDebugMode};

/// Rasterization and material-shading pipeline for [`MeshletMesh`] geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshletVisibilityMode {
    /// Standard forward PBR meshlet rasterization (default, runs on all downlevel/WebGL2 adapters).
    #[default]
    Forward,
    /// Two-stage visibility-buffer pipeline: writes a packed `R32Uint` triangle/cluster/instance ID
    /// (`((pair_idx + 1) << 7) | local_tri`) + depth in a thin geometry pass with zero shading,
    /// then resolves full PBR + IBL + shadows once per visible pixel using analytical barycentrics
    /// and explicit `textureSampleGrad` derivatives. Automatically falls back to [`Self::Forward`]
    /// on adapters without sufficient fragment storage buffers.
    VisibilityBuffer,
}

/// One per-instance transform, linear RGB tint, and material-table index inside an instanced
/// [`MeshletMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletInstance {
    /// Instance transform relative to the parent [`MeshletMesh`]'s scene-graph node.
    pub transform: Transform,
    /// Linear RGB tint multiplied against the resolved material albedo.
    pub color: [f32; 3],
    /// Material slot index into the [`MeshletMesh::materials`] or `MeshletPass`
    /// [`GpuMeshletMaterial`] table (`0` by default).
    pub material_index: u32,
}

impl Default for MeshletInstance {
    #[inline]
    fn default() -> Self {
        Self::new(Transform::IDENTITY)
    }
}

impl MeshletInstance {
    /// Creates an untinted [`MeshletInstance`] at `transform` with `material_index = 0`.
    #[inline]
    #[must_use]
    pub const fn new(transform: Transform) -> Self {
        Self {
            transform,
            color: [1.0, 1.0, 1.0],
            material_index: 0,
        }
    }

    /// Creates an untinted [`MeshletInstance`] at local `(x, y, z)`.
    #[inline]
    #[must_use]
    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::new(Transform::from_xyz(x, y, z))
    }

    /// Sets local position.
    #[inline]
    #[must_use]
    pub const fn with_position(mut self, position: Vec3) -> Self {
        self.transform.position = position;
        self
    }

    /// Sets local `(x, y, z)` position.
    #[inline]
    #[must_use]
    pub const fn with_xyz(mut self, x: f32, y: f32, z: f32) -> Self {
        self.transform.position = Vec3::new(x, y, z);
        self
    }

    /// Sets local rotation.
    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.transform.rotation = rotation;
        self
    }

    /// Sets local non-uniform scale.
    #[inline]
    #[must_use]
    pub const fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale across all three axes.
    #[inline]
    #[must_use]
    pub const fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Sets the linear RGB tint multiplier.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Sets the tint multiplier from an sRGB hex color (e.g. `0xd8c4a0`), decoded to linear RGB.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex: u32) -> Self {
        self.color = srgb_to_linear(hex_rgb(hex));
        self
    }

    /// Sets the material index into the [`MeshletMesh::materials`] or `MeshletPass`
    /// [`GpuMeshletMaterial`] table.
    #[inline]
    #[must_use]
    pub const fn with_material_index(mut self, material_index: u32) -> Self {
        self.material_index = material_index;
        self
    }
}

/// High-poly virtualized mesh rendered via continuous [`MeshletDag`] LOD and per-cluster frustum,
/// normal-cone backface, and GPU Hi-Z occlusion culling.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshletMesh {
    /// Optional debug label.
    pub name: String,
    /// Shared hierarchical meshlet cluster DAG.
    pub dag: Arc<MeshletDag>,
    /// Surface PBR / physical material.
    pub material: StandardMaterial,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional per-instance transforms and tints sharing [`Self::dag`]. When empty, renders a
    /// single instance at [`Self::transform`]; when non-empty, GPU-driven instanced cluster
    /// culling evaluates per-instance DAG LOD, frustum, normal-cone, and Hi-Z occlusion in a
    /// single indirect pass.
    pub instances: Vec<MeshletInstance>,
    /// Maximum tolerable projected simplification error in screen pixels (default `1.5`).
    pub lod_error_threshold_px: f32,
    /// Replaces material albedo with deterministic per-cluster / per-LOD debug colors while
    /// preserving directional/IBL surface shading and [`crate::ColorHookValues`].
    pub debug_cluster_colors: bool,
    /// Optional frozen camera override used for DAG LOD cut, frustum, normal-cone, and Hi-Z
    /// culling while the live render camera orbits freely around the frozen cut.
    pub cull_camera: Option<Camera>,
    /// Disables backface culling and normal-cone backface cluster rejection (`false` by default).
    pub double_sided: bool,
    /// Whether this mesh casts shadows into the shadow atlas (default `true`).
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether camera frustum culling applies to this mesh and its clusters (default `true`).
    pub frustum_culled: bool,
    /// Rasterization & material-shading path ([`MeshletVisibilityMode::Forward`] by default).
    pub visibility_mode: MeshletVisibilityMode,
    /// Optional explicit index into `MeshletPass`'s global [`GpuMeshletMaterial`] table for
    /// single-instance draws.
    pub material_index: Option<u32>,
    /// Optional local [`GpuMeshletMaterial`] palette indexed by [`MeshletInstance::material_index`].
    pub materials: Vec<GpuMeshletMaterial>,
    /// Visibility-buffer & cluster debug visualization mode ([`MeshletVisDebugMode::Shaded`] by
    /// default).
    pub debug_mode: MeshletVisDebugMode,
}

impl MeshletMesh {
    /// Creates a PBR-shaded [`MeshletMesh`] at [`Transform::IDENTITY`] with
    /// [`DEFAULT_LOD_ERROR_THRESHOLD_PX`] (`1.5` px).
    pub fn new(dag: Arc<MeshletDag>, material: impl Into<StandardMaterial>) -> Self {
        Self {
            name: String::from("meshlet_mesh"),
            dag,
            material: material.into(),
            transform: Transform::IDENTITY,
            instances: Vec::new(),
            lod_error_threshold_px: DEFAULT_LOD_ERROR_THRESHOLD_PX,
            debug_cluster_colors: false,
            cull_camera: None,
            double_sided: false,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
            visibility_mode: MeshletVisibilityMode::Forward,
            material_index: None,
            materials: Vec::new(),
            debug_mode: MeshletVisDebugMode::Shaded,
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the [`MeshletDag`].
    #[must_use]
    pub fn with_dag(mut self, dag: Arc<MeshletDag>) -> Self {
        self.dag = dag;
        self
    }

    /// Replaces the surface [`StandardMaterial`].
    #[must_use]
    pub fn with_material(mut self, material: impl Into<StandardMaterial>) -> Self {
        self.material = material.into();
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

    /// Sets the maximum projected screen-space LOD error threshold in pixels (`>= 0.0`).
    #[must_use]
    pub fn with_lod_error_threshold_px(mut self, threshold_px: f32) -> Self {
        self.lod_error_threshold_px = if threshold_px.is_finite() {
            threshold_px.max(0.0)
        } else {
            DEFAULT_LOD_ERROR_THRESHOLD_PX
        };
        self
    }

    /// Enables or disables deterministic per-cluster debug color visualization.
    #[must_use]
    pub fn with_debug_cluster_colors(mut self, enabled: bool) -> Self {
        self.debug_cluster_colors = enabled;
        self
    }

    /// Overrides (freezes) the camera used for cluster culling and LOD cut selection (`None` uses
    /// the active render camera).
    #[must_use]
    pub fn with_cull_camera(mut self, camera: Option<Camera>) -> Self {
        self.cull_camera = camera;
        self
    }

    /// Controls double-sided rendering (`false` by default).
    #[must_use]
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Controls whether this mesh casts real-time shadows into shadow maps.
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Controls whether this mesh receives shadows from shadow-casting lights.
    #[must_use]
    pub fn with_receive_shadow(mut self, receive_shadow: bool) -> Self {
        self.receive_shadow = receive_shadow;
        self
    }

    /// Controls whether camera frustum culling applies to this mesh and its clusters.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Attaches per-instance transforms and tints sharing this meshlet DAG.
    #[must_use]
    pub fn with_instances(mut self, instances: impl Into<Vec<MeshletInstance>>) -> Self {
        self.instances = instances.into();
        self
    }

    /// Appends one [`MeshletInstance`] to this meshlet DAG batch.
    #[must_use]
    pub fn push_instance(mut self, instance: MeshletInstance) -> Self {
        self.instances.push(instance);
        self
    }

    /// Selects the rasterization & material-shading path (`Forward` or `VisibilityBuffer`).
    #[must_use]
    pub const fn with_visibility_mode(mut self, mode: MeshletVisibilityMode) -> Self {
        self.visibility_mode = mode;
        self
    }

    /// Sets an explicit material index into `MeshletPass`'s [`GpuMeshletMaterial`] table.
    #[must_use]
    pub const fn with_material_index(mut self, material_index: u32) -> Self {
        self.material_index = Some(material_index);
        self
    }

    /// Attaches a multi-material [`GpuMeshletMaterial`] palette indexed by
    /// [`MeshletInstance::material_index`].
    #[must_use]
    pub fn with_materials(mut self, materials: impl Into<Vec<GpuMeshletMaterial>>) -> Self {
        self.materials = materials.into();
        self
    }

    /// Appends one [`GpuMeshletMaterial`] to this meshlet batch's material palette.
    #[must_use]
    pub fn push_material(mut self, material: GpuMeshletMaterial) -> Self {
        self.materials.push(material);
        self
    }

    /// Sets the visibility-buffer & cluster debug visualization mode.
    #[must_use]
    pub const fn with_debug_mode(mut self, mode: MeshletVisDebugMode) -> Self {
        self.debug_mode = mode;
        self
    }
}

/// Stored [`MeshletMesh`] attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshletMeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Shared hierarchical meshlet cluster DAG.
    pub dag: Arc<MeshletDag>,
    /// Surface PBR / physical material.
    pub material: StandardMaterial,
    /// Optional per-instance transforms and tints relative to [`Self::node`].
    pub instances: Vec<MeshletInstance>,
    /// Maximum tolerable projected simplification error in screen pixels.
    pub lod_error_threshold_px: f32,
    /// Whether per-cluster debug colors are shown instead of material albedo.
    pub debug_cluster_colors: bool,
    /// Optional frozen culling camera override (`None` uses the active render camera).
    pub cull_camera: Option<Camera>,
    /// Double-sided rendering toggle.
    pub double_sided: bool,
    /// Whether this mesh casts shadows.
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows.
    pub receive_shadow: bool,
    /// Whether camera frustum culling applies to this mesh.
    pub frustum_culled: bool,
    /// Rasterization & material-shading path (`Forward` or `VisibilityBuffer`).
    pub visibility_mode: MeshletVisibilityMode,
    /// Optional explicit material index into `MeshletPass`'s [`GpuMeshletMaterial`] table.
    pub material_index: Option<u32>,
    /// Optional multi-material [`GpuMeshletMaterial`] palette indexed by
    /// [`MeshletInstance::material_index`].
    pub materials: Vec<GpuMeshletMaterial>,
    /// Visibility-buffer & cluster debug visualization mode.
    pub debug_mode: MeshletVisDebugMode,
}

impl MeshletMeshEntry {
    /// Effective [`MeshletVisDebugMode`], honoring legacy [`Self::debug_cluster_colors`] when
    /// [`Self::debug_mode`] is [`MeshletVisDebugMode::Shaded`].
    #[inline]
    pub const fn effective_debug_mode(&self) -> MeshletVisDebugMode {
        if !matches!(self.debug_mode, MeshletVisDebugMode::Shaded) {
            self.debug_mode
        } else if self.debug_cluster_colors {
            MeshletVisDebugMode::Clusters
        } else {
            MeshletVisDebugMode::Shaded
        }
    }
    /// Effective double-sided flag (`self.double_sided || self.material.double_sided`).
    #[inline]
    pub fn is_double_sided(&self) -> bool {
        self.double_sided || self.material.double_sided
    }

    /// Local-space [`Aabb`] of the meshlet hierarchy (or the union of all [`Self::instances`]),
    /// if non-empty.
    #[inline]
    pub fn local_bounds(&self) -> Option<Aabb> {
        let base = self.dag.local_aabb?;
        if self.instances.is_empty() {
            return Some(base);
        }
        let mut iter = self.instances.iter();
        let first = iter.next()?;
        let mut union = transform_aabb(base, first.transform.local_matrix());
        for inst in iter {
            let b = transform_aabb(base, inst.transform.local_matrix());
            union.min = union.min.min(b.min);
            union.max = union.max.max(b.max);
        }
        Some(union)
    }
}
