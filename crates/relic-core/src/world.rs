//! High-level Three.js-style [`Scene`], [`Group`], [`Mesh`], [`SkinnedMesh`], [`Sprite`],
//! [`LineSegments`], [`Points`], and [`RibbonCurve`] containers built on [`SceneGraph`].

use std::sync::Arc;

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::camera::{Camera, Ray};
use crate::color::{hex_rgb, srgb_to_linear};
use crate::geometry::{Geometry, MeshData};
use crate::lod::{Lod, LodEntry};
use crate::material::{
    AmbientLight, BlendMode, DirectionalLight, Fog, HemisphereLight, PointLight, ShaderMaterial,
    SpotLight, StandardMaterial,
};
use crate::raycast::{Collider, ColliderShape, RayHit, Raycaster, raycast_aabb};
use crate::scene::{NodeId, SceneGraph, Transform};
use crate::skin::{MorphTarget, SkinnedMesh, SkinnedMeshEntry, evaluate_morph_vertices};
use crate::texture::{Texture2D, TextureId};

/// Handle to a transform group node in a [`Scene`] (alias for [`NodeId`]).
pub type Group = NodeId;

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
    /// Whether this mesh participates in [`Scene::pick`] raycasting.
    pub pickable: bool,
    /// Whether this mesh casts shadows into the shadow atlas (default `true`).
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows from shadow-casting lights (default `true`).
    pub receive_shadow: bool,
    /// Whether camera frustum culling may skip this mesh when offscreen (default `true`).
    pub frustum_culled: bool,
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
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
        }
    }

    /// Creates a custom-shader mesh at [`Transform::IDENTITY`].
    pub fn from_shader(geometry: Geometry, shader: ShaderMaterial) -> Self {
        Self {
            name: String::from("shader_mesh"),
            geometry,
            material: StandardMaterial::default(),
            shader: Some(shader),
            morph_targets: Arc::from([]),
            morph_weights: Vec::new(),
            transform: Transform::IDENTITY,
            pickable: true,
            cast_shadow: true,
            receive_shadow: true,
            frustum_culled: true,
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

    /// Controls whether [`Scene::pick`] tests this mesh.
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
}

/// Stored mesh attachment for a node in [`Scene`].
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
    /// Monotonic counter incremented whenever [`Self::morph_weights`] change via [`Scene::set_morph_weights`].
    pub morph_generation: u64,
    /// Whether [`Scene::pick`] includes this mesh.
    pub pickable: bool,
    /// Whether this mesh casts shadows.
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows.
    pub receive_shadow: bool,
    /// Whether camera frustum culling applies to this mesh.
    pub frustum_culled: bool,
}

impl MeshEntry {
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
        Some(MeshData::new(vertices, base.indices))
    }
}

/// A camera-facing 3D billboard (`THREE.Sprite` analogue) for flares, markers, decals, and icons.
#[derive(Clone, Debug, PartialEq)]
pub struct Sprite {
    /// Optional debug label.
    pub name: String,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// World-space `(width, height)` before parent/node scale.
    pub size: Vec2,
    /// **Linear** RGBA tint and opacity multiplier.
    pub color: [f32; 4],
    /// Optional 2D texture (`None` renders a solid/tinted quad).
    pub texture: Option<TextureId>,
    /// Sub-rectangle `[u0, v0, u1, v1]` in UV space (defaults to `[0.0, 0.0, 1.0, 1.0]`).
    pub uv_rect: [f32; 4],
    /// Screen-plane counter-clockwise roll angle in radians.
    pub rotation_2d: f32,
    /// Surface blending mode (`BlendMode::Alpha` by default).
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer (`false` by default).
    pub depth_write: bool,
    /// Locks vertical `+Y` axis in world space (cylindrical billboard) instead of full camera-plane alignment.
    pub cylindrical: bool,
    /// Whether [`Scene::pick`] includes this sprite as a bounding sphere (`true` by default; pass
    /// `.with_pickable(false)` for decorative glow halos).
    pub pickable: bool,
    /// Whether camera frustum culling may skip this sprite when offscreen (default `true`).
    pub frustum_culled: bool,
}

impl Sprite {
    /// Creates an alpha-blended camera-facing sprite of `size` and **linear** `linear_rgba` color.
    pub fn new(size: Vec2, linear_rgba: [f32; 4]) -> Self {
        Self {
            name: String::from("sprite"),
            transform: Transform::IDENTITY,
            size: size.abs(),
            color: linear_rgba,
            texture: None,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            rotation_2d: 0.0,
            blend_mode: BlendMode::Alpha,
            depth_write: false,
            cylindrical: false,
            pickable: true,
            frustum_culled: true,
        }
    }

    /// Creates an alpha-blended sprite of `(width, height)` from an sRGB `0xRRGGBB` hex color and `opacity`.
    pub fn from_hex(width: f32, height: f32, hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self::new(Vec2::new(width, height), [r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Attaches a [`TextureId`].
    #[must_use]
    pub fn with_texture(mut self, texture: TextureId) -> Self {
        self.texture = Some(texture);
        self
    }

    /// Sets the atlas UV sub-rectangle `[u0, v0, u1, v1]`.
    #[must_use]
    pub fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    /// Sets 2D screen-plane rotation in radians.
    #[must_use]
    pub fn with_rotation_2d(mut self, radians: f32) -> Self {
        self.rotation_2d = radians;
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[must_use]
    pub fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Replaces the [`BlendMode`].
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Controls whether this sprite writes to the depth buffer.
    #[must_use]
    pub fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Enables or disables cylindrical (`+Y`-axis locked) billboarding.
    #[must_use]
    pub fn with_cylindrical(mut self, cylindrical: bool) -> Self {
        self.cylindrical = cylindrical;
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

    /// Sets local scale.
    #[must_use]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.transform.scale = scale;
        self
    }

    /// Sets local uniform scale.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Controls whether [`Scene::pick`] tests this sprite.
    #[must_use]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }

    /// Controls whether camera frustum culling may skip this sprite when offscreen.
    #[must_use]
    pub fn with_frustum_culled(mut self, frustum_culled: bool) -> Self {
        self.frustum_culled = frustum_culled;
        self
    }
}

/// Stored sprite attachment for a node in [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// World-space `(width, height)` before node scale.
    pub size: Vec2,
    /// **Linear** RGBA tint and opacity.
    pub color: [f32; 4],
    /// Optional 2D texture.
    pub texture: Option<TextureId>,
    /// Atlas UV sub-rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Screen-plane roll angle in radians.
    pub rotation_2d: f32,
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer.
    pub depth_write: bool,
    /// Cylindrical (`+Y`-locked) vs spherical camera-facing orientation.
    pub cylindrical: bool,
    /// Whether [`Scene::pick`] tests this sprite.
    pub pickable: bool,
    /// Whether camera frustum culling applies to this sprite.
    pub frustum_culled: bool,
}

/// One colored endpoint vertex of a [`LineSegments`] object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineVertexData {
    /// Local-space endpoint position.
    pub pos: Vec3,
    /// **Linear** RGBA vertex color.
    pub color: [f32; 4],
}

impl LineVertexData {
    /// Creates a line endpoint vertex from position and **linear** RGBA color.
    #[inline]
    pub const fn new(pos: Vec3, color: [f32; 4]) -> Self {
        Self { pos, color }
    }

    /// Creates a line endpoint vertex from position, sRGB `0xRRGGBB` hex color, and `opacity`.
    #[inline]
    pub fn from_hex(pos: Vec3, hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self {
            pos,
            color: [r, g, b, opacity.clamp(0.0, 1.0)],
        }
    }
}

/// Disjoint 3D line-segment pairs (`THREE.LineSegments` analogue) for wireframes, floor grids,
/// gizmo axes, bounding boxes, and debug rays.
#[derive(Clone, Debug, PartialEq)]
pub struct LineSegments {
    /// Optional debug label.
    pub name: String,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Even-length list of segment endpoint pairs `(v[0]..v[1])`, `(v[2]..v[3])`, …
    pub vertices: Vec<LineVertexData>,
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer.
    pub depth_write: bool,
}

impl LineSegments {
    /// Creates uniform-colored 3D line segments from `[start, end]` pairs and **linear** RGBA color.
    pub fn new(segments: &[[Vec3; 2]], linear_rgba: [f32; 4]) -> Self {
        let mut vertices = Vec::with_capacity(segments.len() * 2);
        for &[a, b] in segments {
            vertices.push(LineVertexData::new(a, linear_rgba));
            vertices.push(LineVertexData::new(b, linear_rgba));
        }
        let translucent = linear_rgba[3] < 1.0;
        Self {
            name: String::from("lines"),
            transform: Transform::IDENTITY,
            vertices,
            blend_mode: if translucent {
                BlendMode::Alpha
            } else {
                BlendMode::Opaque
            },
            depth_write: !translucent,
        }
    }

    /// Creates uniform-colored 3D line segments from an sRGB `0xRRGGBB` hex color and `opacity`.
    pub fn from_hex(segments: &[[Vec3; 2]], hex_srgb: u32, opacity: f32) -> Self {
        let [r, g, b] = srgb_to_linear(hex_rgb(hex_srgb));
        Self::new(segments, [r, g, b, opacity.clamp(0.0, 1.0)])
    }

    /// Creates per-vertex colored line segments (truncating any trailing unpaired odd vertex).
    pub fn from_colored_vertices(mut vertices: Vec<LineVertexData>) -> Self {
        let even_len = vertices.len() & !1;
        vertices.truncate(even_len);
        let translucent = vertices.iter().any(|v| v.color[3] < 1.0);
        Self {
            name: String::from("lines"),
            transform: Transform::IDENTITY,
            vertices,
            blend_mode: if translucent {
                BlendMode::Alpha
            } else {
                BlendMode::Opaque
            },
            depth_write: !translucent,
        }
    }

    /// Extracts deduplicated wireframe edges from `geometry` via [`crate::MeshData::unique_edges`].
    pub fn wireframe(geometry: &Geometry, hex_srgb: u32, opacity: f32) -> Self {
        let edges = geometry.to_mesh_data().unique_edges();
        Self::from_hex(&edges, hex_srgb, opacity).with_name("wireframe")
    }

    /// Builds a horizontal `XZ` floor grid of `size × size` on `Y = 0` centered at the origin with
    /// `divisions` cells along each axis.
    pub fn grid(size: f32, divisions: u32, hex_srgb: u32, opacity: f32) -> Self {
        let half = size.abs() * 0.5;
        let divs = divisions.max(1);
        let mut segments = Vec::with_capacity(((divs + 1) * 2) as usize);
        for i in 0..=divs {
            let t = i as f32 / divs as f32;
            let c = -half + t * (2.0 * half);
            segments.push([Vec3::new(c, 0.0, -half), Vec3::new(c, 0.0, half)]);
            segments.push([Vec3::new(-half, 0.0, c), Vec3::new(half, 0.0, c)]);
        }
        Self::from_hex(&segments, hex_srgb, opacity).with_name("grid")
    }

    /// Builds RGB coordinate axes (`+X` red, `+Y` green, `+Z` blue) of `length` from the local origin.
    pub fn axes(length: f32) -> Self {
        let len = length.abs().max(1e-4);
        let red = [1.0, 0.0, 0.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        Self::from_colored_vertices(vec![
            LineVertexData::new(Vec3::ZERO, red),
            LineVertexData::new(Vec3::new(len, 0.0, 0.0), red),
            LineVertexData::new(Vec3::ZERO, green),
            LineVertexData::new(Vec3::new(0.0, len, 0.0), green),
            LineVertexData::new(Vec3::ZERO, blue),
            LineVertexData::new(Vec3::new(0.0, 0.0, len), blue),
        ])
        .with_name("axes")
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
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

    /// Sets local uniform scale.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }

    /// Replaces the surface [`BlendMode`].
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[must_use]
    pub fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Controls whether draws write to the depth buffer.
    #[must_use]
    pub fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }
}

/// Stored line-segments attachment for a node in [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct LineEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Even-length endpoint vertex pairs.
    pub vertices: Vec<LineVertexData>,
    /// Surface blending mode.
    pub blend_mode: BlendMode,
    /// Whether draws write to the depth buffer.
    pub depth_write: bool,
}

/// Appearance settings for a [`Points`] cloud (`THREE.PointsMaterial` analogue).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointsMaterial {
    /// **Linear** RGB base tint.
    pub color: [f32; 3],
    /// Opacity multiplier in `0.0..=1.0`.
    pub opacity: f32,
    /// Particle diameter (in world units when [`Self::size_attenuation`] is `true`, or logical
    /// screen pixels when `false`).
    pub size: f32,
    /// When `true` (default), point size scales with perspective distance; when `false`, points
    /// maintain a constant screen-space pixel diameter.
    pub size_attenuation: bool,
    /// Surface blending mode (`BlendMode::Alpha` by default).
    pub blend_mode: BlendMode,
    /// Whether particles write to the depth buffer (`false` by default).
    pub depth_write: bool,
    /// Optional sprite texture (`None` renders procedural anti-aliased soft circular discs).
    pub texture: Option<TextureId>,
}

impl Default for PointsMaterial {
    fn default() -> Self {
        Self::new([1.0, 1.0, 1.0], 0.1)
    }
}

impl PointsMaterial {
    /// Creates a point-cloud material from **linear** RGB color and particle `size`.
    #[inline]
    pub const fn new(linear_rgb: [f32; 3], size: f32) -> Self {
        Self {
            color: linear_rgb,
            opacity: 1.0,
            size: if size > 1e-4 { size } else { 1e-4 },
            size_attenuation: true,
            blend_mode: BlendMode::Alpha,
            depth_write: false,
            texture: None,
        }
    }

    /// Creates a point-cloud material from an sRGB `0xRRGGBB` hex color and particle `size`.
    #[inline]
    pub fn from_hex(hex_srgb: u32, size: f32) -> Self {
        Self::new(srgb_to_linear(hex_rgb(hex_srgb)), size)
    }

    /// Sets particle opacity (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// Configures additive glow blending (`BlendMode::Additive`, `depth_write = false`).
    #[inline]
    #[must_use]
    pub const fn additive(mut self) -> Self {
        self.blend_mode = BlendMode::Additive;
        self.depth_write = false;
        self
    }

    /// Replaces the surface [`BlendMode`].
    #[inline]
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Controls whether particles write to the depth buffer.
    #[inline]
    #[must_use]
    pub const fn with_depth_write(mut self, depth_write: bool) -> Self {
        self.depth_write = depth_write;
        self
    }

    /// Attaches a particle sprite texture.
    #[inline]
    #[must_use]
    pub const fn with_texture(mut self, texture: TextureId) -> Self {
        self.texture = Some(texture);
        self
    }

    /// Toggles world-space perspective attenuation (`true`) vs constant pixel diameter (`false`).
    #[inline]
    #[must_use]
    pub const fn with_size_attenuation(mut self, size_attenuation: bool) -> Self {
        self.size_attenuation = size_attenuation;
        self
    }
}

/// Instanced 3D point cloud / particle system (`THREE.Points` analogue).
#[derive(Clone, Debug, PartialEq)]
pub struct Points {
    /// Optional debug label.
    pub name: String,
    /// Local transform relative to parent group (or world root).
    pub transform: Transform,
    /// Local-space particle positions.
    pub positions: Vec<Vec3>,
    /// Optional per-point **linear** RGBA multipliers (empty = `[1.0, 1.0, 1.0, 1.0]` for all points).
    pub colors: Vec<[f32; 4]>,
    /// Optional per-point size multipliers (empty = `1.0` for all points).
    pub sizes: Vec<f32>,
    /// Shared particle material.
    pub material: PointsMaterial,
}

impl Points {
    /// Creates a point cloud from `positions` and `material`.
    pub fn new(positions: Vec<Vec3>, material: PointsMaterial) -> Self {
        Self {
            name: String::from("points"),
            transform: Transform::IDENTITY,
            positions,
            colors: Vec::new(),
            sizes: Vec::new(),
            material,
        }
    }

    /// Sets optional per-point **linear** RGBA color multipliers.
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 4]>) -> Self {
        self.colors = colors;
        self
    }

    /// Sets optional per-point size multipliers.
    #[must_use]
    pub fn with_sizes(mut self, sizes: Vec<f32>) -> Self {
        self.sizes = sizes;
        self
    }

    /// Sets the debug name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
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

    /// Sets local uniform scale.
    #[must_use]
    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.transform.scale = Vec3::splat(s);
        self
    }
}

/// Stored point-cloud attachment for a node in [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct PointsEntry {
    /// Owning scene-graph node.
    pub node: NodeId,
    /// Local-space particle positions.
    pub positions: Vec<Vec3>,
    /// Optional per-point **linear** RGBA color multipliers.
    pub colors: Vec<[f32; 4]>,
    /// Optional per-point size multipliers.
    pub sizes: Vec<f32>,
    /// Shared particle material.
    pub material: PointsMaterial,
}

/// A glowing 3D curve rendered by `relic-render`'s `RibbonPass`.
#[derive(Clone, Debug, PartialEq)]
pub enum RibbonCurve {
    /// Quadratic Bézier curve `p0 → ctrl → p1`.
    Bezier {
        /// Start point.
        p0: Vec3,
        /// Control point.
        ctrl: Vec3,
        /// End point.
        p1: Vec3,
        /// World-space ribbon width.
        width: f32,
        /// **Linear** RGBA color.
        color: [f32; 4],
        /// Subdivision segments.
        segments: u32,
    },
    /// Open or closed 3D polyline.
    Polyline {
        /// Polyline vertices.
        points: Vec<Vec3>,
        /// Connect the final vertex back to the first.
        closed: bool,
        /// World-space ribbon width.
        width: f32,
        /// **Linear** RGBA color.
        color: [f32; 4],
    },
}

impl RibbonCurve {
    /// A quadratic Bézier curve with **linear** RGB color and `alpha`.
    pub fn bezier(
        p0: Vec3,
        ctrl: Vec3,
        p1: Vec3,
        width: f32,
        linear_rgb: [f32; 3],
        alpha: f32,
        segments: u32,
    ) -> Self {
        Self::Bezier {
            p0,
            ctrl,
            p1,
            width,
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], alpha],
            segments,
        }
    }

    /// A quadratic Bézier curve from an sRGB `0xRRGGBB` hex color and `alpha`.
    pub fn bezier_hex(
        p0: Vec3,
        ctrl: Vec3,
        p1: Vec3,
        width: f32,
        hex_srgb: u32,
        alpha: f32,
        segments: u32,
    ) -> Self {
        Self::bezier(
            p0,
            ctrl,
            p1,
            width,
            srgb_to_linear(hex_rgb(hex_srgb)),
            alpha,
            segments,
        )
    }

    /// A 3D polyline or closed loop with **linear** RGB color and `alpha`.
    pub fn polyline(
        points: Vec<Vec3>,
        closed: bool,
        width: f32,
        linear_rgb: [f32; 3],
        alpha: f32,
    ) -> Self {
        Self::Polyline {
            points,
            closed,
            width,
            color: [linear_rgb[0], linear_rgb[1], linear_rgb[2], alpha],
        }
    }

    /// A 3D polyline or closed loop from an sRGB `0xRRGGBB` hex color and `alpha`.
    pub fn polyline_hex(
        points: Vec<Vec3>,
        closed: bool,
        width: f32,
        hex_srgb: u32,
        alpha: f32,
    ) -> Self {
        Self::polyline(
            points,
            closed,
            width,
            srgb_to_linear(hex_rgb(hex_srgb)),
            alpha,
        )
    }
}

/// A Three.js-style 3D scene: hierarchical [`SceneGraph`], [`Mesh`] / [`Sprite`] /
/// [`LineSegments`] / [`Points`] attachments, [`RibbonCurve`]s, [`Texture2D`] arena, lights
/// ([`AmbientLight`], [`HemisphereLight`], [`DirectionalLight`]s, [`PointLight`]s, [`SpotLight`]s),
/// and optional [`Fog`].
#[derive(Clone, Debug)]
pub struct Scene {
    graph: SceneGraph,
    meshes: Vec<MeshEntry>,
    skinned_meshes: Vec<SkinnedMeshEntry>,
    lods: Vec<LodEntry>,
    sprites: Vec<SpriteEntry>,
    lines: Vec<LineEntry>,
    points: Vec<PointsEntry>,
    ribbons: Vec<RibbonCurve>,
    textures: Vec<Texture2D>,
    extra_directional_lights: Vec<DirectionalLight>,
    point_lights: Vec<PointLight>,
    spot_lights: Vec<SpotLight>,
    /// **Linear** RGB background clear color.
    pub background: [f32; 3],
    /// Ambient fill light.
    pub ambient_light: AmbientLight,
    /// Optional two-color sky/ground hemisphere fill light.
    pub hemisphere_light: Option<HemisphereLight>,
    /// Primary directional key light.
    pub directional_light: DirectionalLight,
    /// Optional distance fog.
    pub fog: Option<Fog>,
    /// Studio specular / environment reflection multiplier (`1.0` = default).
    pub environment_intensity: f32,
    /// Edge bevel highlight on box geometries (`0.0` disables; default `0.14`).
    pub box_bevel: f32,
    /// Animation time in seconds passed to animated shaders (such as ribbon pulses and custom WGSL).
    pub time: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    /// Creates an empty scene with dark studio background (`0x07080b`) and balanced studio lights.
    pub fn new() -> Self {
        Self {
            graph: SceneGraph::new(),
            meshes: Vec::new(),
            skinned_meshes: Vec::new(),
            lods: Vec::new(),
            sprites: Vec::new(),
            lines: Vec::new(),
            points: Vec::new(),
            ribbons: Vec::new(),
            textures: Vec::new(),
            extra_directional_lights: Vec::new(),
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            background: srgb_to_linear(hex_rgb(0x07080b)),
            ambient_light: AmbientLight::default(),
            hemisphere_light: None,
            directional_light: DirectionalLight::default(),
            fog: None,
            environment_intensity: 1.0,
            box_bevel: 0.14,
            time: 0.0,
        }
    }

    /// Sets the background clear color from an sRGB `0xRRGGBB` hex literal.
    #[must_use]
    pub fn with_background(mut self, hex_srgb: u32) -> Self {
        self.background = srgb_to_linear(hex_rgb(hex_srgb));
        self
    }

    /// Sets the ambient light.
    #[must_use]
    pub fn with_ambient_light(mut self, light: AmbientLight) -> Self {
        self.ambient_light = light;
        self
    }

    /// Sets the sky/ground [`HemisphereLight`].
    #[must_use]
    pub fn with_hemisphere_light(mut self, light: HemisphereLight) -> Self {
        self.hemisphere_light = Some(light);
        self
    }

    /// Sets the primary directional key light.
    #[must_use]
    pub fn with_directional_light(mut self, light: DirectionalLight) -> Self {
        self.directional_light = light;
        self
    }

    /// Enables linear distance fog.
    #[must_use]
    pub fn with_fog(mut self, fog: Fog) -> Self {
        self.fog = Some(fog);
        self
    }

    /// Sets studio environment specular / reflection intensity (`1.0` = default).
    #[must_use]
    pub fn with_environment_intensity(mut self, intensity: f32) -> Self {
        self.environment_intensity = intensity.max(0.0);
        self
    }

    /// Sets box-edge bevel strength (`0.0..=0.4`).
    #[must_use]
    pub fn with_box_bevel(mut self, bevel: f32) -> Self {
        self.box_bevel = bevel.max(0.0);
        self
    }

    /// Underlying [`SceneGraph`].
    pub fn graph(&self) -> &SceneGraph {
        &self.graph
    }

    /// Mutable access to the underlying [`SceneGraph`].
    pub fn graph_mut(&mut self) -> &mut SceneGraph {
        &mut self.graph
    }

    /// Registers a [`Texture2D`] in this scene and returns its [`TextureId`].
    pub fn add_texture(&mut self, tex: Texture2D) -> TextureId {
        let id = TextureId::from_raw(self.textures.len() as u32);
        self.textures.push(tex);
        id
    }

    /// Looks up a registered [`Texture2D`] by [`TextureId`].
    pub fn texture(&self, id: TextureId) -> Option<&Texture2D> {
        self.textures.get(id.index())
    }

    /// All registered [`Texture2D`]s indexed by [`TextureId::index`].
    pub fn textures(&self) -> &[Texture2D] {
        &self.textures
    }

    /// Replaces the [`Texture2D`] stored at `id`; returns `false` if `id` is out of range.
    pub fn replace_texture(&mut self, id: TextureId, tex: Texture2D) -> bool {
        if let Some(slot) = self.textures.get_mut(id.index()) {
            *slot = tex;
            true
        } else {
            false
        }
    }

    /// Appends an additional [`DirectionalLight`] (beyond [`Self::directional_light`]) and returns
    /// its slice index.
    pub fn add_directional_light(&mut self, light: DirectionalLight) -> usize {
        let idx = self.extra_directional_lights.len();
        self.extra_directional_lights.push(light);
        idx
    }

    /// Additional directional lights added via [`Self::add_directional_light`].
    pub fn extra_directional_lights(&self) -> &[DirectionalLight] {
        &self.extra_directional_lights
    }

    /// Mutable slice of additional directional lights.
    pub fn extra_directional_lights_mut(&mut self) -> &mut [DirectionalLight] {
        &mut self.extra_directional_lights
    }

    /// Appends a [`PointLight`] and returns its index in [`Self::point_lights`].
    pub fn add_point_light(&mut self, light: PointLight) -> usize {
        let idx = self.point_lights.len();
        self.point_lights.push(light);
        idx
    }

    /// Registered point lights.
    pub fn point_lights(&self) -> &[PointLight] {
        &self.point_lights
    }

    /// Mutable access to registered point lights for per-frame animation.
    pub fn point_lights_mut(&mut self) -> &mut [PointLight] {
        &mut self.point_lights
    }

    /// Appends a [`SpotLight`] and returns its index in [`Self::spot_lights`].
    pub fn add_spot_light(&mut self, light: SpotLight) -> usize {
        let idx = self.spot_lights.len();
        self.spot_lights.push(light);
        idx
    }

    /// Registered spotlights.
    pub fn spot_lights(&self) -> &[SpotLight] {
        &self.spot_lights
    }

    /// Mutable access to registered spotlights for per-frame animation.
    pub fn spot_lights_mut(&mut self) -> &mut [SpotLight] {
        &mut self.spot_lights
    }

    /// Clears all dynamic extra directional, point, and spot lights (keeping [`Self::ambient_light`],
    /// [`Self::hemisphere_light`], and primary [`Self::directional_light`]).
    pub fn clear_extra_lights(&mut self) {
        self.extra_directional_lights.clear();
        self.point_lights.clear();
        self.spot_lights.clear();
    }

    /// Adds a root transform group.
    pub fn add_group(&mut self, name: impl Into<String>, transform: Transform) -> Group {
        self.graph.add_root(name, transform)
    }

    /// Adds a child transform group under `parent`.
    pub fn add_group_to(
        &mut self,
        parent: Group,
        name: impl Into<String>,
        transform: Transform,
    ) -> Group {
        self.graph.add_child(parent, name, transform)
    }

    /// Three.js-style alias for [`Self::add_mesh`]: adds a root [`Mesh`] and returns its [`NodeId`].
    #[inline]
    pub fn add(&mut self, mesh: Mesh) -> NodeId {
        self.add_mesh(mesh)
    }

    /// Adds a root [`Mesh`] and returns its [`NodeId`].
    pub fn add_mesh(&mut self, mesh: Mesh) -> NodeId {
        self.push_mesh_entry(None, mesh)
    }

    /// Adds a [`Mesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_mesh_to(&mut self, parent: Group, mesh: Mesh) -> NodeId {
        self.push_mesh_entry(Some(parent), mesh)
    }

    fn push_mesh_entry(&mut self, parent: Option<Group>, mesh: Mesh) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, &mesh.name, mesh.transform),
            None => self.graph.add_root(&mesh.name, mesh.transform),
        };
        self.attach_mesh_on_node(node, mesh);
        node
    }

    pub(crate) fn attach_mesh_on_node(&mut self, node: NodeId, mut mesh: Mesh) {
        if !mesh.morph_targets.is_empty() {
            mesh.morph_weights.resize(mesh.morph_targets.len(), 0.0);
        }
        self.meshes.push(MeshEntry {
            node,
            geometry: mesh.geometry,
            material: mesh.material,
            shader: mesh.shader,
            morph_targets: mesh.morph_targets,
            morph_weights: mesh.morph_weights,
            morph_generation: 0,
            pickable: mesh.pickable,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            frustum_culled: mesh.frustum_culled,
        });
    }

    /// Adds a root [`SkinnedMesh`] and returns its [`NodeId`].
    pub fn add_skinned_mesh(&mut self, mesh: SkinnedMesh) -> NodeId {
        self.push_skinned_mesh_entry(None, mesh)
    }

    /// Adds a [`SkinnedMesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_skinned_mesh_to(&mut self, parent: Group, mesh: SkinnedMesh) -> NodeId {
        self.push_skinned_mesh_entry(Some(parent), mesh)
    }

    fn push_skinned_mesh_entry(&mut self, parent: Option<Group>, mesh: SkinnedMesh) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, &mesh.name, mesh.transform),
            None => self.graph.add_root(&mesh.name, mesh.transform),
        };
        self.attach_skinned_mesh_on_node(node, mesh);
        node
    }

    pub(crate) fn attach_skinned_mesh_on_node(&mut self, node: NodeId, mut mesh: SkinnedMesh) {
        if !mesh.morph_targets.is_empty() {
            mesh.morph_weights.resize(mesh.morph_targets.len(), 0.0);
        }
        self.skinned_meshes.push(SkinnedMeshEntry {
            node,
            base_mesh: mesh.base_mesh,
            joints: mesh.joints,
            weights: mesh.weights,
            morph_targets: mesh.morph_targets,
            morph_weights: mesh.morph_weights,
            morph_generation: 0,
            skeleton: mesh.skeleton,
            material: mesh.material,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            pickable: mesh.pickable,
            frustum_culled: mesh.frustum_culled,
        });
    }

    /// Registered skinned meshes.
    pub fn skinned_meshes(&self) -> &[SkinnedMeshEntry] {
        &self.skinned_meshes
    }

    /// Looks up the [`SkinnedMeshEntry`] attached to `id`.
    pub fn skinned_mesh(&self, id: NodeId) -> Option<&SkinnedMeshEntry> {
        self.skinned_meshes.iter().find(|s| s.node == id)
    }

    /// Mutable access to the [`SkinnedMeshEntry`] attached to `id`.
    pub fn skinned_mesh_mut(&mut self, id: NodeId) -> Option<&mut SkinnedMeshEntry> {
        self.skinned_meshes.iter_mut().find(|s| s.node == id)
    }

    /// Removes all [`SkinnedMeshEntry`] attachments (preserving vector capacity).
    pub fn clear_skinned_meshes(&mut self) {
        self.skinned_meshes.clear();
    }

    /// Adds a root [`Lod`] multi-resolution object and returns its [`NodeId`].
    pub fn add_lod(&mut self, lod: Lod) -> NodeId {
        self.push_lod_entry(None, lod)
    }

    /// Adds a [`Lod`] multi-resolution object as a child of `parent` and returns its [`NodeId`].
    pub fn add_lod_to(&mut self, parent: Group, lod: Lod) -> NodeId {
        self.push_lod_entry(Some(parent), lod)
    }

    fn push_lod_entry(&mut self, parent: Option<Group>, lod: Lod) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, &lod.name, lod.transform),
            None => self.graph.add_root(&lod.name, lod.transform),
        };
        self.lods.push(lod.into_entry(node));
        node
    }

    /// Registered multi-resolution [`LodEntry`] objects.
    pub fn lods(&self) -> &[LodEntry] {
        &self.lods
    }

    /// Looks up the [`LodEntry`] attached to `id`.
    pub fn lod(&self, id: NodeId) -> Option<&LodEntry> {
        self.lods.iter().find(|l| l.node == id)
    }

    /// Mutable access to the [`LodEntry`] attached to `id`.
    pub fn lod_mut(&mut self, id: NodeId) -> Option<&mut LodEntry> {
        self.lods.iter_mut().find(|l| l.node == id)
    }

    /// Removes all [`LodEntry`] attachments (preserving vector capacity).
    pub fn clear_lods(&mut self) {
        self.lods.clear();
    }

    /// Adds a root [`Sprite`] billboard and returns its [`NodeId`].
    pub fn add_sprite(&mut self, sprite: Sprite) -> NodeId {
        self.push_sprite_entry(None, sprite)
    }

    /// Adds a [`Sprite`] billboard as a child of `parent` and returns its [`NodeId`].
    pub fn add_sprite_to(&mut self, parent: Group, sprite: Sprite) -> NodeId {
        self.push_sprite_entry(Some(parent), sprite)
    }

    fn push_sprite_entry(&mut self, parent: Option<Group>, sprite: Sprite) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, sprite.name, sprite.transform),
            None => self.graph.add_root(sprite.name, sprite.transform),
        };
        self.sprites.push(SpriteEntry {
            node,
            size: sprite.size,
            color: sprite.color,
            texture: sprite.texture,
            uv_rect: sprite.uv_rect,
            rotation_2d: sprite.rotation_2d,
            blend_mode: sprite.blend_mode,
            depth_write: sprite.depth_write,
            cylindrical: sprite.cylindrical,
            pickable: sprite.pickable,
            frustum_culled: sprite.frustum_culled,
        });
        node
    }

    /// Registered sprites.
    pub fn sprites(&self) -> &[SpriteEntry] {
        &self.sprites
    }

    /// Mutable access to the [`SpriteEntry`] attached to `id`.
    pub fn sprite_mut(&mut self, id: NodeId) -> Option<&mut SpriteEntry> {
        self.sprites.iter_mut().find(|s| s.node == id)
    }

    /// Removes all [`SpriteEntry`] attachments (preserving vector capacity).
    pub fn clear_sprites(&mut self) {
        self.sprites.clear();
    }

    /// Adds root [`LineSegments`] and returns its [`NodeId`].
    pub fn add_lines(&mut self, lines: LineSegments) -> NodeId {
        self.push_line_entry(None, lines)
    }

    /// Adds [`LineSegments`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_lines_to(&mut self, parent: Group, lines: LineSegments) -> NodeId {
        self.push_line_entry(Some(parent), lines)
    }

    fn push_line_entry(&mut self, parent: Option<Group>, mut lines: LineSegments) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, lines.name, lines.transform),
            None => self.graph.add_root(lines.name, lines.transform),
        };
        let even_len = lines.vertices.len() & !1;
        lines.vertices.truncate(even_len);
        self.lines.push(LineEntry {
            node,
            vertices: lines.vertices,
            blend_mode: lines.blend_mode,
            depth_write: lines.depth_write,
        });
        node
    }

    /// Registered line-segment sets.
    pub fn lines(&self) -> &[LineEntry] {
        &self.lines
    }

    /// Mutable access to the [`LineEntry`] attached to `id`.
    pub fn lines_mut(&mut self, id: NodeId) -> Option<&mut LineEntry> {
        self.lines.iter_mut().find(|l| l.node == id)
    }

    /// Removes all [`LineEntry`] attachments (preserving vector capacity).
    pub fn clear_lines(&mut self) {
        self.lines.clear();
    }

    /// Adds a root [`Points`] cloud and returns its [`NodeId`].
    pub fn add_points(&mut self, points: Points) -> NodeId {
        self.push_points_entry(None, points)
    }

    /// Adds a [`Points`] cloud as a child of `parent` and returns its [`NodeId`].
    pub fn add_points_to(&mut self, parent: Group, points: Points) -> NodeId {
        self.push_points_entry(Some(parent), points)
    }

    fn push_points_entry(&mut self, parent: Option<Group>, points: Points) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, points.name, points.transform),
            None => self.graph.add_root(points.name, points.transform),
        };
        self.points.push(PointsEntry {
            node,
            positions: points.positions,
            colors: points.colors,
            sizes: points.sizes,
            material: points.material,
        });
        node
    }

    /// Registered point clouds.
    pub fn points(&self) -> &[PointsEntry] {
        &self.points
    }

    /// Mutable access to the [`PointsEntry`] attached to `id`.
    pub fn points_mut(&mut self, id: NodeId) -> Option<&mut PointsEntry> {
        self.points.iter_mut().find(|p| p.node == id)
    }

    /// Removes all [`PointsEntry`] attachments (preserving vector capacity).
    pub fn clear_points(&mut self) {
        self.points.clear();
    }

    /// Adds a 3D [`RibbonCurve`].
    pub fn add_ribbon(&mut self, ribbon: RibbonCurve) {
        self.ribbons.push(ribbon);
    }

    /// Removes all [`RibbonCurve`]s (preserving capacity for per-frame dynamic curves).
    pub fn clear_ribbons(&mut self) {
        self.ribbons.clear();
    }

    /// Registered meshes.
    pub fn meshes(&self) -> &[MeshEntry] {
        &self.meshes
    }

    /// Mutable access to the [`MeshEntry`] attached to `id`.
    pub fn mesh_mut(&mut self, id: NodeId) -> Option<&mut MeshEntry> {
        self.meshes.iter_mut().find(|m| m.node == id)
    }

    /// Registered ribbons.
    pub fn ribbons(&self) -> &[RibbonCurve] {
        &self.ribbons
    }

    /// Mutates a node's local [`Transform`].
    pub fn transform_mut(&mut self, id: NodeId) -> Option<&mut Transform> {
        self.graph.transform_mut(id)
    }

    /// Sets `id`'s local visibility flag (hiding or showing its whole subtree).
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> bool {
        self.graph.set_visible(id, visible)
    }

    /// Mutates the [`StandardMaterial`] of the mesh, skinned mesh, or LOD object attached to `id`.
    pub fn material_mut(&mut self, id: NodeId) -> Option<&mut StandardMaterial> {
        if let Some(m) = self.meshes.iter_mut().find(|m| m.node == id) {
            return Some(&mut m.material);
        }
        if let Some(s) = self.skinned_meshes.iter_mut().find(|s| s.node == id) {
            return Some(&mut s.material);
        }
        self.lods
            .iter_mut()
            .find(|l| l.node == id)
            .map(|l| &mut l.material)
    }

    /// Updates morph-target weights on the [`MeshEntry`] or [`SkinnedMeshEntry`] attached to `id`,
    /// incrementing its `morph_generation` whenever the effective weights change.
    ///
    /// Returns `false` if `id` is neither a mesh nor a skinned mesh.
    pub fn set_morph_weights(&mut self, id: NodeId, weights: &[f32]) -> bool {
        if let Some(m) = self.meshes.iter_mut().find(|m| m.node == id) {
            apply_morph_weights_update(
                m.morph_targets.len(),
                &mut m.morph_weights,
                weights,
                &mut m.morph_generation,
            );
            return true;
        }
        if let Some(s) = self.skinned_meshes.iter_mut().find(|s| s.node == id) {
            apply_morph_weights_update(
                s.morph_targets.len(),
                &mut s.morph_weights,
                weights,
                &mut s.morph_generation,
            );
            return true;
        }
        false
    }

    /// Current morph-target weights on the [`MeshEntry`] or [`SkinnedMeshEntry`] attached to `id`.
    pub fn morph_weights(&self, id: NodeId) -> Option<&[f32]> {
        if let Some(m) = self.meshes.iter().find(|m| m.node == id) {
            return Some(&m.morph_weights);
        }
        self.skinned_meshes
            .iter()
            .find(|s| s.node == id)
            .map(|s| s.morph_weights.as_slice())
    }

    /// Mutates the custom [`ShaderMaterial`] of the mesh attached to `id` (if present).
    pub fn shader_mut(&mut self, id: NodeId) -> Option<&mut ShaderMaterial> {
        self.meshes
            .iter_mut()
            .find(|m| m.node == id)
            .and_then(|m| m.shader.as_mut())
    }

    /// Composed world matrix of `id`.
    pub fn world_matrix(&self, id: NodeId) -> Mat4 {
        self.graph.world_matrix(id)
    }

    /// Composed world-space origin of `id` ([`Vec3::ZERO`] for an unknown id).
    pub fn world_position(&self, id: NodeId) -> Vec3 {
        self.graph.world_position(id)
    }

    /// Builds a reusable world-space [`Raycaster`] over every visible, pickable [`Mesh`],
    /// [`SkinnedMesh`], and [`Sprite`] in the scene (`Sphere`, `Box`, and `Plane` use exact `O(1)`
    /// analytic shapes when unmorphed; morphed meshes, `SkinnedMesh`es, `Custom`, `Cylinder`,
    /// `Cone`, `Torus`, and `Capsule` use exact Möller–Trumbore [`Collider::mesh`]).
    pub fn raycaster(&self) -> Raycaster<NodeId> {
        let worlds = self.graph.world_matrices();
        let mut caster = Raycaster::new();
        for entry in &self.meshes {
            if !entry.pickable || !self.graph.world_visible(entry.node) {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let double_sided = entry.is_double_sided();
            if let Some(morphed) = entry.morphed_mesh_data() {
                caster.push(Collider::mesh(
                    entry.node,
                    Arc::new(morphed),
                    world,
                    double_sided,
                ));
                continue;
            }
            push_geometry_collider(
                &mut caster,
                entry.node,
                &entry.geometry,
                world,
                double_sided,
            );
        }

        for lod in &self.lods {
            if !lod.pickable || !self.graph.world_visible(lod.node) {
                continue;
            }
            let Some((_, geometry)) = lod.select_level_at_distance(0.0) else {
                continue;
            };
            let world = worlds
                .get(lod.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            push_geometry_collider(
                &mut caster,
                lod.node,
                geometry,
                world,
                lod.material.double_sided,
            );
        }

        for skinned in &self.skinned_meshes {
            if !skinned.pickable || !self.graph.world_visible(skinned.node) {
                continue;
            }
            let deformed = skinned.deformed_world_mesh(&worlds);
            if !deformed.is_empty() {
                caster.push(Collider::mesh(
                    skinned.node,
                    Arc::new(deformed),
                    Mat4::IDENTITY,
                    skinned.material.double_sided,
                ));
            }
        }

        for sprite in &self.sprites {
            if !sprite.pickable || !self.graph.world_visible(sprite.node) {
                continue;
            }
            let world = worlds
                .get(sprite.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let (scale, _, pos) = world.to_scale_rotation_translation();
            let radius = 0.5 * sprite.size.abs().max_element() * scale.abs().max_element();
            if radius > 0.0 {
                caster.push(Collider::sphere(sprite.node, pos, radius));
            }
        }

        caster
    }

    /// Raycasts every visible, pickable [`Mesh`], [`SkinnedMesh`], and [`Sprite`] in the scene and
    /// returns the nearest exact [`RayHit`].
    ///
    /// Unmorphed `Sphere`, `Box` (exact OBB), `Plane` (exact finite quad), and `Sprite` test in
    /// `O(1)` with zero allocations; parametric meshes (`Cylinder`, `Cone`, `Torus`, `Capsule`),
    /// morphed meshes, and deformed [`SkinnedMesh`]es test their local/world [`crate::Aabb`] in
    /// `O(1)` first before running Möller–Trumbore triangle intersection.
    pub fn pick(&self, ray: &Ray) -> Option<RayHit<NodeId>> {
        if ray.dir.length_squared() < 1e-12 {
            return None;
        }
        let worlds = self.graph.world_matrices();
        let mut best: Option<RayHit<NodeId>> = None;

        for entry in &self.meshes {
            if !entry.pickable || !self.graph.world_visible(entry.node) {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let double_sided = entry.is_double_sided();
            let candidate = if let Some(morphed) = entry.morphed_mesh_data() {
                let Some(local_aabb) = morphed.local_aabb() else {
                    continue;
                };
                if !pierces_local_aabb_closer(ray, &local_aabb, world, best.as_ref()) {
                    continue;
                }
                morphed
                    .raycast_world_with_aabb(ray, &local_aabb, world, double_sided)
                    .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
            } else {
                raycast_geometry_entry(&entry.geometry, world, double_sided, ray, best.as_ref())
            };

            if let Some((distance, normal, uv, face_index)) = candidate
                && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: entry.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index,
                });
            }
        }

        for lod in &self.lods {
            if !lod.pickable || !self.graph.world_visible(lod.node) {
                continue;
            }
            let world = worlds
                .get(lod.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let world_pos = world.w_axis.truncate();
            let Some((_, geometry)) = lod.select_level(ray.origin, world_pos) else {
                continue;
            };
            if let Some((distance, normal, uv, face_index)) = raycast_geometry_entry(
                geometry,
                world,
                lod.material.double_sided,
                ray,
                best.as_ref(),
            ) && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: lod.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index,
                });
            }
        }

        for skinned in &self.skinned_meshes {
            if !skinned.pickable || !self.graph.world_visible(skinned.node) {
                continue;
            }
            let deformed = skinned.deformed_world_mesh(&worlds);
            let Some(world_aabb) = deformed.local_aabb() else {
                continue;
            };
            let Some(aabb_hit) = raycast_aabb(ray, &world_aabb) else {
                continue;
            };
            if best.is_some_and(|bh| aabb_hit.t >= bh.distance) {
                continue;
            }
            if let Some(hit) = deformed.raycast_sided(ray, skinned.material.double_sided)
                && best.is_none_or(|bh| hit.distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: skinned.node,
                    distance: hit.distance,
                    point: hit.point,
                    normal: hit.normal,
                    uv: hit.uv,
                    face_index: Some(hit.face_index),
                });
            }
        }

        for sprite in &self.sprites {
            if !sprite.pickable || !self.graph.world_visible(sprite.node) {
                continue;
            }
            let world = worlds
                .get(sprite.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let (scale, _, pos) = world.to_scale_rotation_translation();
            let radius = 0.5 * sprite.size.abs().max_element() * scale.abs().max_element();
            if radius <= 0.0 {
                continue;
            }
            let shape = ColliderShape::Sphere {
                center: pos,
                radius,
            };
            if let Some((distance, normal, uv, face_index)) = shape.raycast_hit(ray)
                && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: sprite.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index,
                });
            }
        }

        best
    }

    /// One-liner screen-space raycast: unprojects `(sx, sy)` inside a `(width, height)` viewport
    /// through `camera` and returns the nearest visible, pickable [`RayHit`].
    pub fn pick_screen(
        &self,
        camera: &Camera,
        sx: f32,
        sy: f32,
        width: f32,
        height: f32,
    ) -> Option<RayHit<NodeId>> {
        self.pick(&camera.screen_ray(sx, sy, width, height))
    }
}

fn push_geometry_collider(
    caster: &mut Raycaster<NodeId>,
    node: NodeId,
    geometry: &Geometry,
    world: Mat4,
    double_sided: bool,
) {
    match geometry {
        Geometry::Sphere { radius, .. } => {
            let (scale, rot, pos) = world.to_scale_rotation_translation();
            let abs_scale = scale.abs();
            let uniform = (abs_scale.max_element() - abs_scale.min_element()) <= 1e-5;
            let unrotated = rot.angle_between(Quat::IDENTITY) <= 1e-5;
            if uniform && unrotated {
                caster.push(Collider::sphere(node, pos, radius.abs() * abs_scale.x));
            } else {
                caster.push(Collider::ellipsoid(node, radius.abs(), world));
            }
        }
        Geometry::Box(size) => {
            caster.push(Collider::obb(node, size.abs() * 0.5, world));
        }
        Geometry::Plane(ext) => {
            caster.push(Collider::plane_quad(
                node,
                ext.abs() * 0.5,
                world,
                double_sided,
            ));
        }
        Geometry::Custom(mesh_arc) => {
            caster.push(Collider::mesh(
                node,
                Arc::clone(mesh_arc),
                world,
                double_sided,
            ));
        }
        Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Torus { .. }
        | Geometry::Capsule { .. } => {
            caster.push(Collider::mesh(
                node,
                Arc::new(geometry.to_mesh_data()),
                world,
                double_sided,
            ));
        }
    }
}

fn raycast_geometry_entry(
    geometry: &Geometry,
    world: Mat4,
    double_sided: bool,
    ray: &Ray,
    best: Option<&RayHit<NodeId>>,
) -> Option<(f32, Vec3, Vec2, Option<usize>)> {
    match geometry {
        Geometry::Sphere { radius, .. } => {
            let (scale, rot, pos) = world.to_scale_rotation_translation();
            let abs_scale = scale.abs();
            let uniform = (abs_scale.max_element() - abs_scale.min_element()) <= 1e-5;
            let unrotated = rot.angle_between(Quat::IDENTITY) <= 1e-5;
            let shape = if uniform && unrotated {
                ColliderShape::Sphere {
                    center: pos,
                    radius: radius.abs() * abs_scale.x,
                }
            } else {
                ColliderShape::Ellipsoid {
                    radius: radius.abs(),
                    world,
                }
            };
            shape.raycast_hit(ray)
        }
        Geometry::Box(size) => ColliderShape::Obb {
            half_extents: size.abs() * 0.5,
            world,
        }
        .raycast_hit(ray),
        Geometry::Plane(ext) => ColliderShape::PlaneQuad {
            half_extents: ext.abs() * 0.5,
            world,
            double_sided,
        }
        .raycast_hit(ray),
        Geometry::Custom(mesh_arc) => {
            let local_aabb = mesh_arc.local_aabb()?;
            if !pierces_local_aabb_closer(ray, &local_aabb, world, best) {
                return None;
            }
            mesh_arc
                .raycast_world_with_aabb(ray, &local_aabb, world, double_sided)
                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
        }
        Geometry::Cylinder { .. }
        | Geometry::Cone { .. }
        | Geometry::Torus { .. }
        | Geometry::Capsule { .. } => {
            let local_aabb = geometry.local_aabb()?;
            if !pierces_local_aabb_closer(ray, &local_aabb, world, best) {
                return None;
            }
            geometry
                .to_mesh_data()
                .raycast_world_with_aabb(ray, &local_aabb, world, double_sided)
                .map(|h| (h.distance, h.normal, h.uv, Some(h.face_index)))
        }
    }
}

fn apply_morph_weights_update(
    target_count: usize,
    dst: &mut Vec<f32>,
    src: &[f32],
    generation: &mut u64,
) {
    let desired_len = if target_count > 0 {
        target_count
    } else {
        src.len()
    };
    let mut changed = dst.len() != desired_len;
    if !changed {
        for (i, &cur) in dst.iter().enumerate() {
            let raw = src.get(i).copied().unwrap_or(0.0);
            let next = if raw.is_finite() { raw + 0.0 } else { 0.0 };
            let prev = cur + 0.0;
            if prev.to_bits() != next.to_bits() {
                changed = true;
                break;
            }
        }
    }
    if changed {
        dst.clear();
        dst.reserve(desired_len);
        for i in 0..desired_len {
            let raw = src.get(i).copied().unwrap_or(0.0);
            dst.push(if raw.is_finite() { raw + 0.0 } else { 0.0 });
        }
        *generation = generation.wrapping_add(1);
    }
}

fn pierces_local_aabb_closer(
    ray: &Ray,
    local_aabb: &crate::raycast::Aabb,
    world: Mat4,
    best: Option<&RayHit<NodeId>>,
) -> bool {
    if world.determinant().abs() <= 1e-12 {
        return false;
    }
    let inv = world.inverse();
    let local_origin = inv.transform_point3(ray.origin);
    let local_dir_unnorm = inv.transform_vector3(ray.dir);
    let local_dir_len = local_dir_unnorm.length();
    if local_dir_len <= 1e-12 {
        return false;
    }
    let local_ray = Ray {
        origin: local_origin,
        dir: local_dir_unnorm / local_dir_len,
    };
    let Some(aabb_hit) = raycast_aabb(&local_ray, local_aabb) else {
        return false;
    };
    let world_min_t = aabb_hit.t / local_dir_len;
    best.is_none_or(|bh| world_min_t < bh.distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::PerspectiveCamera;
    use crate::geometry::{
        BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, PlaneGeometry,
        SphereGeometry, TorusGeometry,
    };

    #[test]
    fn scene_hierarchy_picks_transformed_child_mesh() {
        let mut scene = Scene::new().with_background(0x07080b);
        let group = scene.add_group("pedestal", Transform::from_xyz(2.0, 1.0, 0.0));
        let sphere_id = scene.add_mesh_to(
            group,
            Mesh::new(SphereGeometry::new(0.6, 24), StandardMaterial::gold())
                .with_xyz(0.0, 1.5, 0.0),
        );
        let _plinth_id = scene.add_mesh_to(
            group,
            Mesh::new(
                BoxGeometry::new(1.2, 0.4, 1.2),
                StandardMaterial::obsidian(),
            ),
        );

        let sphere_world = scene.world_position(sphere_id);
        assert!(sphere_world.distance(Vec3::new(2.0, 2.5, 0.0)) < 1e-5);

        let cam = PerspectiveCamera::new(0.6, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(2.0, 2.5, 8.0), sphere_world);
        let hit = scene
            .pick_screen(&cam, 640.0, 360.0, 1280.0, 720.0)
            .expect("sphere hit");
        assert_eq!(hit.tag, sphere_id);
        assert!(hit.normal.z > 0.99);
    }

    #[test]
    fn custom_mesh_picking_visibility_and_hex_builders_work_without_cloning() {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_environment_intensity(1.5);
        assert!((scene.environment_intensity - 1.5).abs() < 1e-6);

        let custom = Geometry::custom(crate::geometry::box_mesh(Vec3::ONE));
        let ingot = scene.add(
            Mesh::new(custom, StandardMaterial::metal_hex(0xffcb52, 0.08))
                .with_xyz(-1.5, 0.5, 0.0)
                .with_uniform_scale(0.8)
                .with_rotation(Quat::from_rotation_y(0.4)),
        );
        scene.add_ribbon(RibbonCurve::bezier_hex(
            Vec3::ZERO,
            Vec3::Y,
            Vec3::X,
            0.05,
            0xf4c75c,
            0.8,
            12,
        ));

        let target = scene.world_position(ingot);
        let cam =
            PerspectiveCamera::new(0.6, 1.5, 0.1, 50.0).look_at(Vec3::new(-1.5, 0.5, 5.0), target);
        let hit = scene
            .pick_screen(&cam, 450.0, 300.0, 900.0, 600.0)
            .expect("custom ingot hit");
        assert_eq!(hit.tag, ingot);
        assert!(hit.face_index.is_some());

        assert!(scene.set_visible(ingot, false));
        assert!(
            scene
                .pick_screen(&cam, 450.0, 300.0, 900.0, 600.0)
                .is_none()
        );
    }

    #[test]
    fn scene_pick_exact_torus_hole_rotated_nonuniform_normals_and_double_sided_shaders() {
        let mut scene = Scene::new();
        let torus = scene.add(Mesh::new(
            TorusGeometry::new(2.0, 0.35, 24, 48),
            StandardMaterial::gold(),
        ));
        let backdrop = scene.add(
            Mesh::from_shader(
                PlaneGeometry::new(6.0, 6.0),
                ShaderMaterial::from_fragment("@fragment fn fs_main() {}").with_double_sided(true),
            )
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
            .with_xyz(0.0, 0.0, -3.0),
        );

        // Ray straight through the torus hole hits the backdrop plane behind it, NOT the torus!
        let hole_ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        let hole_hit = scene.pick(&hole_ray).expect("backdrop through torus hole");
        assert_eq!(hole_hit.tag, backdrop);
        assert!((hole_hit.distance - 8.0).abs() < 1e-4);
        assert!((hole_hit.uv - Vec2::splat(0.5)).length() < 1e-4);

        // Ray aimed at torus major ring hits the torus with triangle face_index.
        let ring_ray = Ray::new(Vec3::new(2.0, 0.0, 5.0), Vec3::NEG_Z);
        let ring_hit = scene.pick(&ring_ray).expect("torus ring");
        assert_eq!(ring_hit.tag, torus);
        assert!(ring_hit.face_index.is_some());

        // Non-uniformly scaled & rotated sphere/ellipsoid normal follows inverse-transpose!
        let mut ell_scene = Scene::new();
        let rot = Quat::from_rotation_z(0.6);
        let scale = Vec3::new(2.0, 0.5, 1.0);
        let ell = ell_scene.add(
            Mesh::new(SphereGeometry::new(1.0, 32), StandardMaterial::chrome())
                .with_scale(scale)
                .with_rotation(rot),
        );
        // Shoot ray at local point (1/sqrt(2), 1/sqrt(2), 0) transformed to world space.
        let local_p = Vec3::new(1.0, 1.0, 0.0).normalize();
        let world_m = ell_scene.world_matrix(ell);
        let world_p = world_m.transform_point3(local_p);
        let expected_n = (world_m.inverse().transpose().transform_vector3(local_p)).normalize();
        let ell_ray = Ray::new(world_p + expected_n * 4.0, -expected_n);
        let ell_hit = ell_scene.pick(&ell_ray).expect("ellipsoid hit");
        assert_eq!(ell_hit.tag, ell);
        assert!((ell_hit.point - world_p).length() < 1e-4);
        assert!((ell_hit.normal - expected_n).length() < 1e-4);

        // Cylinder, Cone, and Capsule all pick cleanly and match Scene::raycaster().
        let mut prim_scene = Scene::new();
        let cyl = prim_scene.add(
            Mesh::new(
                CylinderGeometry::uniform(0.5, 2.0, 20),
                StandardMaterial::copper(),
            )
            .with_xyz(-3.0, 0.0, 0.0),
        );
        let cone = prim_scene.add(
            Mesh::new(ConeGeometry::new(0.6, 2.0, 20), StandardMaterial::ceramic())
                .with_xyz(0.0, 0.0, 0.0),
        );
        let cap = prim_scene.add(
            Mesh::new(
                CapsuleGeometry::new(0.5, 1.2, 8, 20),
                StandardMaterial::gold(),
            )
            .with_xyz(3.0, 0.0, 0.0),
        );
        let caster = prim_scene.raycaster();
        for (x, expected) in [(-3.0, cyl), (0.0, cone), (3.0, cap)] {
            let r = Ray::new(Vec3::new(x, 0.0, 5.0), Vec3::NEG_Z);
            let h1 = prim_scene.pick(&r).expect("pick");
            let h2 = caster.cast(&r).expect("caster");
            assert_eq!(h1.tag, expected);
            assert_eq!(h2.tag, expected);
            assert!((h1.distance - h2.distance).abs() < 1e-5);
        }
    }

    #[test]
    fn scene_registers_textures_lights_sprites_lines_and_points() {
        let mut scene =
            Scene::new().with_hemisphere_light(HemisphereLight::new(0x88bbff, 0x221100, 0.4));
        assert!(scene.hemisphere_light.is_some());

        let tex = scene.add_texture(Texture2D::checkerboard(8, 2, 0xffffff, 0x111111));
        assert_eq!(scene.textures().len(), 1);
        let old_cid = scene.texture(tex).expect("tex").content_id();
        assert!(scene.replace_texture(tex, Texture2D::radial_glow(16, 0xffaa00, 2.0)));
        assert_ne!(scene.texture(tex).expect("replaced").content_id(), old_cid);
        assert!(!scene.replace_texture(
            TextureId::from_raw(99),
            Texture2D::solid_rgba8([0; 4], true)
        ));

        scene.add_directional_light(DirectionalLight::new(Vec3::Y, 0.5).with_cast_shadow(true));
        let p_idx = scene.add_point_light(PointLight::new(Vec3::ONE, 0xff8800, 2.0, 8.0));
        let s_idx = scene.add_spot_light(SpotLight::look_at(
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::ZERO,
            0xffffff,
            3.0,
            12.0,
            0.4,
        ));
        assert_eq!(p_idx, 0);
        assert_eq!(s_idx, 0);
        scene.point_lights_mut()[0].intensity = 4.0;
        scene.spot_lights_mut()[0].intensity = 5.0;
        assert_eq!(scene.extra_directional_lights().len(), 1);

        let group = scene.add_group("fx", Transform::from_xyz(0.0, 2.0, 0.0));
        let sp = scene.add_sprite_to(
            group,
            Sprite::from_hex(2.0, 2.0, 0xffcc44, 0.9)
                .with_texture(tex)
                .with_cylindrical(true),
        );
        let ln = scene.add_lines_to(group, LineSegments::axes(1.5));
        let grid = scene.add_lines(LineSegments::grid(10.0, 5, 0x445566, 0.5));
        let wf = scene.add_lines(LineSegments::wireframe(
            &BoxGeometry::cube(1.0),
            0xffffff,
            1.0,
        ));
        let pts = scene.add_points_to(
            group,
            Points::new(
                vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                PointsMaterial::from_hex(0x66ccff, 0.2)
                    .additive()
                    .with_texture(tex),
            )
            .with_sizes(vec![1.0, 1.5, 2.0]),
        );

        assert_eq!(scene.sprites().len(), 1);
        assert_eq!(scene.lines().len(), 3);
        assert_eq!(scene.lines_mut(ln).expect("axes").vertices.len(), 6);
        assert_eq!(scene.lines_mut(grid).expect("grid").vertices.len(), 24);
        assert_eq!(scene.lines_mut(wf).expect("wireframe").vertices.len(), 36);
        assert_eq!(scene.points_mut(pts).expect("pts").positions.len(), 3);

        // Pickable sprite under parent group (0, 2, 0) is hit by a ray aimed at (0, 2, 0).
        let sp_ray = Ray::new(Vec3::new(0.0, 2.0, 5.0), Vec3::NEG_Z);
        assert_eq!(scene.pick(&sp_ray).map(|h| h.tag), Some(sp));
        scene.sprite_mut(sp).expect("sprite").pickable = false;
        assert!(scene.pick(&sp_ray).is_none());

        scene.clear_sprites();
        scene.clear_lines();
        scene.clear_points();
        scene.clear_extra_lights();
        assert!(scene.sprites().is_empty());
        assert!(scene.lines().is_empty());
        assert!(scene.points().is_empty());
        assert!(scene.point_lights().is_empty());
        assert!(scene.spot_lights().is_empty());
        assert!(scene.extra_directional_lights().is_empty());
    }

    #[test]
    fn morphed_mesh_updates_generation_and_raycast_bounds() {
        let mut scene = Scene::new();
        let base_cube = crate::geometry::box_mesh(Vec3::ONE);
        let stretch_x = MorphTarget::new(
            "stretch_pos_x",
            base_cube
                .vertices
                .iter()
                .map(|v| {
                    if v.pos[0] > 0.0 {
                        [2.0, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    }
                })
                .collect(),
        );
        let mesh_id = scene.add_mesh(
            Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold())
                .with_morph_targets(vec![stretch_x], vec![0.0]),
        );
        let group_id = scene.add_group("empty_group", Transform::IDENTITY);

        assert!(!scene.set_morph_weights(group_id, &[1.0]));
        assert_eq!(scene.morph_weights(group_id), None);
        assert_eq!(scene.meshes()[0].morph_generation, 0);
        assert!(scene.meshes()[0].morphed_mesh_data().is_none());

        let stretched_ray = Ray::new(Vec3::new(2.1, 0.0, 5.0), Vec3::NEG_Z);
        assert!(scene.pick(&stretched_ray).is_none());

        // Setting weight to 1.0 stretches +X face from x=0.5 to x=2.5 and bumps generation once.
        assert!(scene.set_morph_weights(mesh_id, &[1.0]));
        assert_eq!(scene.meshes()[0].morph_generation, 1);
        assert!(scene.set_morph_weights(mesh_id, &[1.0]));
        assert_eq!(
            scene.meshes()[0].morph_generation,
            1,
            "identical morph weights must not bump morph_generation"
        );

        let hit = scene.pick(&stretched_ray).expect("morphed mesh hit");
        assert_eq!(hit.tag, mesh_id);
        assert!((hit.point.z - 0.5).abs() < 1e-4);
        assert_eq!(
            scene.raycaster().cast(&stretched_ray).map(|h| h.tag),
            Some(mesh_id)
        );
    }

    #[test]
    fn scene_lod_picks_active_level_at_ray_origin_distance_and_supports_frustum_culled() {
        let mut scene = Scene::new();
        let m = scene.add_mesh(
            Mesh::new(BoxGeometry::cube(0.5), StandardMaterial::obsidian())
                .with_xyz(-5.0, 0.0, 0.0)
                .with_frustum_culled(false),
        );
        assert!(!scene.meshes()[0].frustum_culled);
        let sp = scene.add_sprite(
            Sprite::from_hex(1.0, 1.0, 0xffffff, 1.0)
                .with_xyz(5.0, 0.0, 0.0)
                .with_frustum_culled(false),
        );
        assert!(!scene.sprite_mut(sp).expect("sprite").frustum_culled);
        let _ = m;

        let group = scene.add_group("pillars", Transform::from_xyz(0.0, 1.0, 0.0));
        // Tier 0 (< 10m): wide torus of major radius 1.5 (open hole in center x=0, ring at x=1.5).
        // Tier 1 (>= 10m): solid cube of size 1.0 centered at local origin (hits x=0, misses x=1.5).
        let lod_id = scene.add_lod_to(
            group,
            Lod::new(StandardMaterial::gold())
                .with_name("lod_pillar")
                .add_level(0.0, TorusGeometry::new(1.5, 0.3, 12, 24))
                .add_level(10.0, BoxGeometry::cube(1.0)),
        );
        assert_eq!(scene.lods().len(), 1);
        assert!(scene.lod_mut(lod_id).expect("lod").frustum_culled);

        // Close ray (distance from (0, 1, 5) to (0, 1, 0) is ~5.0 < 10.0 -> Tier 0 torus):
        // Center ray passes cleanly through the torus hole, while ring ray hits!
        let close_center = Ray::new(Vec3::new(0.0, 1.0, 5.0), Vec3::NEG_Z);
        assert!(scene.pick(&close_center).is_none());
        let close_ring = Ray::new(Vec3::new(1.5, 1.0, 5.0), Vec3::NEG_Z);
        assert_eq!(scene.pick(&close_ring).map(|h| h.tag), Some(lod_id));
        assert_eq!(
            scene.raycaster().cast(&close_ring).map(|h| h.tag),
            Some(lod_id)
        );

        // Far ray (distance from (0, 1, 15) to (0, 1, 0) is 15.0 >= 10.0 -> Tier 1 solid cube):
        // Center ray hits the solid cube, while x=1.5 misses!
        let far_center = Ray::new(Vec3::new(0.0, 1.0, 15.0), Vec3::NEG_Z);
        let far_hit = scene.pick(&far_center).expect("far LOD tier 1 cube hit");
        assert_eq!(far_hit.tag, lod_id);
        assert!((far_hit.distance - 14.5).abs() < 1e-4);
        let far_ring = Ray::new(Vec3::new(1.5, 1.0, 15.0), Vec3::NEG_Z);
        assert!(scene.pick(&far_ring).is_none());

        scene.clear_lods();
        assert!(scene.lods().is_empty());
    }
}
