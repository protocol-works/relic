//! [`Mesh`], the renderable object a caller builds, and [`MeshEntry`], the attachment a
//! [`crate::Scene`] stores for it.

use std::sync::Arc;

use glam::{Quat, Vec3};

use crate::geometry::{Geometry, MeshData};
use crate::lightmap::Lightmap;
use crate::material::{ShaderMaterial, StandardMaterial, SurfaceWeathering};
use crate::offscreen::CubeCameraId;
use crate::origin::WorldOrigin;
use crate::raycast::Aabb;
use crate::scene::{NodeId, Transform};
use crate::skin::{MorphTarget, evaluate_morph_vertices, morph_padding};

/// A renderable 3D object combining [`Geometry`], [`StandardMaterial`] (or custom
/// [`ShaderMaterial`]), shadow participation flags, and local [`Transform`].
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// Optional debug label.
    pub name: String,
    /// Local geometry.
    pub geometry: Geometry,
    /// Surface PBR material (used unless [`Self::shader`] is `Some`).
    pub material: StandardMaterial,
    /// Optional custom WGSL shader overriding [`Self::material`].
    pub shader: Option<ShaderMaterial>,
    /// Optional blend-shape morph targets applied in local space.
    pub morph_targets: Arc<[MorphTarget]>,
    /// Initial blend weights aligned with [`Self::morph_targets`].
    pub morph_weights: Vec<f32>,
    /// Transform relative to parent group (or world root).
    pub transform: Transform,
    /// Optional double-precision (`f64`) floating-origin world coordinate anchor (default
    /// [`WorldOrigin::ZERO`], zero cost when zero; see [`Self::with_world_origin`]).
    pub world_origin: WorldOrigin,
    /// Whether this mesh participates in [`crate::Scene::pick`] raycasting.
    pub pickable: bool,
    /// Whether this mesh casts shadows into the shadow atlas (default `true`).
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether camera frustum culling may skip this mesh when offscreen (default `true`).
    pub frustum_culled: bool,
    /// Whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this mesh
    /// (default `true`).
    pub reflect_in_mirrors: bool,
    /// Reflection probe that lights this mesh instead of the scene environment.
    pub env_probe: Option<CubeCameraId>,
    /// Baked light this mesh receives (see [`Lightmap`]).
    pub lightmap: Option<Lightmap>,
}

impl Mesh {
    /// Creates a PBR-shaded mesh at [`Transform::IDENTITY`].
    pub fn new(geometry: Geometry, material: StandardMaterial) -> Self {
        Self {
            name: String::from("mesh"),
            geometry,
            material,
            shader: None,
            morph_targets: Arc::from([]),
            morph_weights: Vec::new(),
            transform: Transform::IDENTITY,
            world_origin: WorldOrigin::ZERO,
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
            reflect_in_mirrors: true,
            env_probe: None,
            lightmap: None,
        }
    }

    /// Creates a custom-shader mesh at [`Transform::IDENTITY`].
    pub fn from_shader(geometry: Geometry, shader: ShaderMaterial) -> Self {
        Self {
            name: String::from("shader_mesh"),
            shader: Some(shader),
            ..Self::new(geometry, StandardMaterial::default())
        }
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Attaches a custom WGSL [`ShaderMaterial`], overriding [`Self::material`] during rendering.
    #[must_use]
    pub fn with_shader(mut self, shader: ShaderMaterial) -> Self {
        self.shader = Some(shader);
        self
    }

    /// Attaches morph targets and initial blend weights (padded with `0.0` or truncated to `targets.len()`).
    #[must_use]
    pub fn with_morph_targets(
        mut self,
        targets: Vec<MorphTarget>,
        mut initial_weights: Vec<f32>,
    ) -> Self {
        initial_weights.resize(targets.len(), 0.0);
        self.morph_targets = Arc::from(targets);
        self.morph_weights = initial_weights;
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

    /// Controls whether [`crate::Scene::pick`] tests this mesh.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether this mesh casts shadows into shadow maps.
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

    /// Controls whether camera frustum culling may skip this mesh when offscreen.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }

    /// Controls whether planar [`crate::Reflector`] and [`crate::Water`] mirror passes draw this
    /// mesh (default `true`; set `false` on tiny clutter or dense props that add draw cost without
    /// changing reflections).
    #[must_use]
    pub fn with_reflect_in_mirrors(mut self, reflect_in_mirrors: bool) -> Self {
        self.reflect_in_mirrors = reflect_in_mirrors;
        self
    }
}

/// Stored mesh attachment for a node in [`crate::Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Geometry.
    pub geometry: Geometry,
    /// Surface PBR material.
    pub material: StandardMaterial,
    /// Optional custom WGSL shader overriding [`Self::material`].
    pub shader: Option<ShaderMaterial>,
    /// Optional local-space morph targets.
    pub morph_targets: Arc<[MorphTarget]>,
    /// Current weight per [`MorphTarget`].
    pub morph_weights: Vec<f32>,
    /// Number renewed whenever [`Self::morph_weights`] change via
    /// [`crate::Scene::set_morph_weights`], or the geometry or targets of a morphed mesh do. No
    /// two meshes with morph targets share one, in this scene or another, except clones of one
    /// scene until either changes. `0` for a mesh that never had any.
    pub morph_generation: u64,
    /// Whether [`crate::Scene::pick`] includes this mesh.
    pub pickable: bool,
    /// Whether this mesh casts shadows.
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows.
    pub receive_shadow: bool,
    /// Whether camera frustum culling applies to this mesh.
    pub frustum_culled: bool,
    /// Whether planar mirror passes draw this mesh.
    pub reflect_in_mirrors: bool,
    /// Reflection probe that lights this mesh instead of the scene environment.
    pub env_probe: Option<CubeCameraId>,
    /// Baked light this mesh receives (see [`Lightmap`]).
    pub lightmap: Option<Lightmap>,
    pub(crate) morph_max_deltas: Arc<[Vec3]>,
}

impl MeshEntry {
    /// Conservative local-space [`Aabb`] padded by active morph-target displacements in
    /// `O(targets)` without running per-vertex morph evaluation.
    pub(crate) fn coarse_local_aabb(&self) -> Option<Aabb> {
        let mut aabb = self.geometry.local_aabb()?;
        let pad = morph_padding(&self.morph_max_deltas, &self.morph_weights);
        if pad != Vec3::ZERO {
            aabb = Aabb::new(aabb.min - pad, aabb.max + pad);
        }
        Some(aabb)
    }

    /// Effective double-sided flag (`shader.double_sided` when a shader is present, else `material.double_sided`).
    #[inline]
    pub fn is_double_sided(&self) -> bool {
        self.shader
            .as_ref()
            .map_or(self.material.double_sided, |s| s.double_sided)
    }

    /// Whether [`Self::morph_targets`] is non-empty and at least one weight has `|w| > 1e-6`.
    #[inline]
    pub fn has_active_morphs(&self) -> bool {
        !self.morph_targets.is_empty()
            && self
                .morph_targets
                .iter()
                .zip(self.morph_weights.iter())
                .any(|(_, &w)| w.is_finite() && w.abs() > 1e-6)
    }

    /// Materializes a morph-deformed [`MeshData`] when [`Self::morph_targets`] is non-empty and
    /// at least one target weight is non-zero (`|w| > 1e-6`); returns `None` when unmorphed.
    pub fn morphed_mesh_data(&self) -> Option<MeshData> {
        if !self.has_active_morphs() {
            return None;
        }
        let base = self.geometry.to_mesh_data();
        let mut vertices = Vec::with_capacity(base.vertices.len());
        evaluate_morph_vertices(
            &base.vertices,
            &self.morph_targets,
            &self.morph_weights,
            &mut vertices,
        );
        Some(MeshData::new(vertices, base.indices).with_lightmap_uvs(base.lightmap_uvs))
    }
}

#[inline]
fn weather_eligible(material: &StandardMaterial) -> bool {
    material.emissive <= 0.01 && !material.is_transparent() && !material.is_transmissive()
}

impl super::Scene {
    /// Propagates `wetness` and `weathering` onto all opaque, non-emissive PBR materials without
    /// touching [`Self::meshes_stamp`] when every material already holds those exact values.
    pub(crate) fn apply_weather_to_materials(
        &mut self,
        wetness: f32,
        weathering: Option<SurfaceWeathering>,
    ) {
        let meshes_dirty = self.meshes.iter().any(|entry| {
            entry.shader.is_none()
                && weather_eligible(&entry.material)
                && (entry.material.wetness.to_bits() != wetness.to_bits()
                    || entry.material.weathering != weathering)
        });
        if meshes_dirty {
            for entry in &mut *self.meshes {
                if entry.shader.is_none() && weather_eligible(&entry.material) {
                    entry.material.wetness = wetness;
                    entry.material.weathering = weathering;
                }
            }
        }
        for instanced in &mut self.instanced_meshes {
            if weather_eligible(&instanced.mesh.material) {
                instanced.mesh.material.wetness = wetness;
                instanced.mesh.material.weathering = weathering;
            }
        }
    }
}
