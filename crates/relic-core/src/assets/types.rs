//! glTF 2.0 / GLB imported scene data model.

use glam::Mat4;

use crate::animation::ClipId;
use crate::geometry::MeshData;
use crate::scene::{NodeId, Transform};
use crate::texture::{Texture2D, TextureFilter, TextureId, TextureWrap};

/// Decoded glTF 2.0 image resource holding raw encoded bytes, optional MIME type, and an optional
/// decoded CPU [`Texture2D`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedImage {
    /// Optional image name.
    pub name: String,
    /// Optional MIME type (`"image/png"`, `"image/jpeg"`, `"image/bmp"`, `"image/x-rgba8"`, etc.).
    pub mime_type: Option<String>,
    /// Raw encoded image payload bytes.
    pub bytes: Vec<u8>,
    /// Decoded [`Texture2D`] (populated by `GltfLoadOptions::image_decoder`, built-in raw/BMP/TGA
    /// decoding, or the `1 × 1` white fallback).
    pub texture: Option<Texture2D>,
}

/// Decoded glTF 2.0 texture pairing an [`ImportedImage`] with sampler [`TextureWrap`] and [`TextureFilter`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedTexture {
    /// Optional texture name.
    pub name: String,
    /// Source image index in [`GltfAsset::images`].
    pub image: Option<usize>,
    /// UV wrapping mode mapped from the glTF sampler's `wrapS`.
    pub wrap: TextureWrap,
    /// Texel filter mapped from the glTF sampler's `magFilter` (or `minFilter`).
    pub filter: TextureFilter,
    /// Ready-to-register [`Texture2D`] configured with wrap, filter, and sRGB/linear color space.
    pub texture: Option<Texture2D>,
}

/// glTF 2.0 material alpha coverage mode (`OPAQUE`, `MASK`, or `BLEND`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImportedAlphaMode {
    /// Fully opaque surface (`"OPAQUE"`).
    #[default]
    Opaque,
    /// Alpha-tested cutout surface (`"MASK"`).
    Mask,
    /// Translucent alpha-blended surface (`"BLEND"`).
    Blend,
}

/// Decoded glTF 2.0 `pbrMetallicRoughness` material descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedMaterial {
    /// Optional material name.
    pub name: String,
    /// **Linear** RGBA `baseColorFactor` (defaults to `[1.0, 1.0, 1.0, 1.0]`).
    pub base_color_factor: [f32; 4],
    /// Metallic factor in `0.0..=1.0` (defaults to `1.0` per glTF 2.0 spec).
    pub metallic_factor: f32,
    /// Perceptual roughness factor in `0.0..=1.0` (defaults to `1.0` per glTF 2.0 spec).
    pub roughness_factor: f32,
    /// Optional index into [`GltfAsset::textures`] for the sRGB `baseColorTexture`.
    pub base_color_texture: Option<usize>,
    /// Optional index into [`GltfAsset::textures`] for the linear `metallicRoughnessTexture`.
    pub metallic_roughness_texture: Option<usize>,
    /// Optional index into [`GltfAsset::textures`] for the linear tangent-space `normalTexture`.
    pub normal_texture: Option<usize>,
    /// Tangent-space normal perturbation multiplier (`normalTexture.scale`, defaults to `1.0`).
    pub normal_scale: f32,
    /// Optional index into [`GltfAsset::textures`] for the linear red-channel `occlusionTexture`.
    pub occlusion_texture: Option<usize>,
    /// Ambient occlusion strength multiplier (`occlusionTexture.strength`, defaults to `1.0`).
    pub occlusion_strength: f32,
    /// **Linear** RGB `emissiveFactor` (defaults to `[0.0, 0.0, 0.0]`).
    pub emissive_factor: [f32; 3],
    /// Optional index into [`GltfAsset::textures`] for the sRGB `emissiveTexture`.
    pub emissive_texture: Option<usize>,
    /// Alpha mode (`OPAQUE`, `MASK`, or `BLEND`).
    pub alpha_mode: ImportedAlphaMode,
    /// Cutoff threshold when [`Self::alpha_mode`] is [`ImportedAlphaMode::Mask`] (defaults to `0.5`).
    pub alpha_cutoff: f32,
    /// Disables backface culling when `true`.
    pub double_sided: bool,
    /// `KHR_materials_clearcoat` lacquer factor in `0.0..=1.0` (defaults to `0.0`).
    pub clearcoat_factor: f32,
    /// `KHR_materials_clearcoat` perceptual roughness in `0.0..=1.0` (defaults to `0.08`).
    pub clearcoat_roughness_factor: f32,
    /// `KHR_materials_transmission` refractive transmission factor in `0.0..=1.0` (defaults to `0.0`).
    pub transmission_factor: f32,
    /// `KHR_materials_ior` dielectric index of refraction (defaults to `1.5`).
    pub ior: f32,
    /// `KHR_materials_volume` `thicknessFactor` (`>= 0.0`, defaults to `0.5`).
    pub thickness_factor: f32,
    /// `KHR_materials_sheen` intensity factor in `0.0..=1.0` (defaults to `0.0`).
    pub sheen_factor: f32,
    /// `KHR_materials_sheen` **linear** RGB `sheenColorFactor` (defaults to `[1.0, 1.0, 1.0]`).
    pub sheen_color_factor: [f32; 3],
    /// `KHR_materials_sheen` perceptual `sheenRoughnessFactor` in `0.0..=1.0` (defaults to `0.5`).
    pub sheen_roughness_factor: f32,
    /// `KHR_materials_volume` **linear** RGB `attenuationColor` (defaults to `[1.0, 1.0, 1.0]`).
    pub attenuation_color: [f32; 3],
    /// `KHR_materials_volume` `attenuationDistance` (`> 0.0`, defaults to [`f32::INFINITY`]).
    pub attenuation_distance: f32,
    /// `KHR_materials_anisotropy` `anisotropyStrength` in `0.0..=1.0` (defaults to `0.0`).
    pub anisotropy_strength: f32,
    /// `KHR_materials_anisotropy` `anisotropyRotation` in radians (defaults to `0.0`).
    pub anisotropy_rotation: f32,
    /// `KHR_materials_iridescence` `iridescenceFactor` in `0.0..=1.0` (defaults to `0.0`).
    pub iridescence_factor: f32,
    /// `KHR_materials_iridescence` `iridescenceIor` (defaults to `1.3`).
    pub iridescence_ior: f32,
    /// `KHR_materials_iridescence` `[iridescenceThicknessMinimum, iridescenceThicknessMaximum]`
    /// in nanometres (defaults to `[100.0, 400.0]`).
    pub iridescence_thickness_range: [f32; 2],
}

impl Default for ImportedMaterial {
    fn default() -> Self {
        Self::new("")
    }
}

impl ImportedMaterial {
    /// Creates a default glTF 2.0 metallic-roughness material (`baseColorFactor = [1, 1, 1, 1]`,
    /// `metallicFactor = 1.0`, `roughnessFactor = 1.0`).
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_texture: None,
            alpha_mode: ImportedAlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            clearcoat_factor: 0.0,
            clearcoat_roughness_factor: 0.08,
            transmission_factor: 0.0,
            ior: 1.5,
            thickness_factor: 0.5,
            sheen_factor: 0.0,
            sheen_color_factor: [1.0, 1.0, 1.0],
            sheen_roughness_factor: 0.5,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: f32::INFINITY,
            anisotropy_strength: 0.0,
            anisotropy_rotation: 0.0,
            iridescence_factor: 0.0,
            iridescence_ior: 1.3,
            iridescence_thickness_range: [100.0, 400.0],
        }
    }

    /// Sets the linear RGBA `baseColorFactor`.
    #[inline]
    #[must_use]
    pub const fn with_base_color(mut self, rgba: [f32; 4]) -> Self {
        self.base_color_factor = rgba;
        self
    }

    /// Sets `metallicFactor` and `roughnessFactor`.
    #[inline]
    #[must_use]
    pub const fn with_metallic_roughness(mut self, metallic: f32, roughness: f32) -> Self {
        self.metallic_factor = metallic;
        self.roughness_factor = roughness;
        self
    }

    /// Binds `baseColorTexture` to glTF texture `index`.
    #[inline]
    #[must_use]
    pub const fn with_base_color_texture(mut self, index: usize) -> Self {
        self.base_color_texture = Some(index);
        self
    }

    /// Binds `metallicRoughnessTexture` to glTF texture `index`.
    #[inline]
    #[must_use]
    pub const fn with_metallic_roughness_texture(mut self, index: usize) -> Self {
        self.metallic_roughness_texture = Some(index);
        self
    }

    /// Binds `normalTexture` to glTF texture `index` with perturbation `scale`.
    #[inline]
    #[must_use]
    pub const fn with_normal_texture(mut self, index: usize, scale: f32) -> Self {
        self.normal_texture = Some(index);
        self.normal_scale = scale;
        self
    }

    /// Sets linear RGB `emissiveFactor` and optional `emissiveTexture` index.
    #[inline]
    #[must_use]
    pub const fn with_emissive(mut self, factor: [f32; 3], texture: Option<usize>) -> Self {
        self.emissive_factor = factor;
        self.emissive_texture = texture;
        self
    }

    /// Sets [`ImportedAlphaMode`].
    #[inline]
    #[must_use]
    pub const fn with_alpha_mode(mut self, mode: ImportedAlphaMode) -> Self {
        self.alpha_mode = mode;
        self
    }

    /// Sets `alphaCutoff` for [`ImportedAlphaMode::Mask`].
    #[inline]
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = cutoff;
        self
    }

    /// Enables or disables two-sided rendering and picking.
    #[inline]
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Binds `occlusionTexture` to glTF texture `index` with AO `strength` (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_occlusion_texture(mut self, index: usize, strength: f32) -> Self {
        self.occlusion_texture = Some(index);
        self.occlusion_strength = strength.clamp(0.0, 1.0);
        self
    }

    /// Sets `KHR_materials_clearcoat` factor and perceptual roughness.
    #[inline]
    #[must_use]
    pub const fn with_clearcoat(mut self, factor: f32, roughness: f32) -> Self {
        self.clearcoat_factor = factor.clamp(0.0, 1.0);
        self.clearcoat_roughness_factor = roughness.clamp(0.0, 1.0);
        self
    }

    /// Sets `KHR_materials_transmission` refractive transmission factor (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub const fn with_transmission(mut self, factor: f32) -> Self {
        self.transmission_factor = factor.clamp(0.0, 1.0);
        self
    }

    /// Sets `KHR_materials_ior` index of refraction (`1.0..=2.5`).
    #[inline]
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior.clamp(1.0, 2.5);
        self
    }

    /// Sets `KHR_materials_volume` `thicknessFactor` (`>= 0.0`).
    #[inline]
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness_factor = if thickness > 0.0 { thickness } else { 0.0 };
        self
    }

    /// Sets `KHR_materials_sheen` intensity, **linear** RGB color, and perceptual roughness.
    #[inline]
    #[must_use]
    pub const fn with_sheen(mut self, factor: f32, color: [f32; 3], roughness: f32) -> Self {
        self.sheen_factor = factor.clamp(0.0, 1.0);
        self.sheen_color_factor = color;
        self.sheen_roughness_factor = roughness.clamp(0.0, 1.0);
        self
    }
}

/// Decoded glTF 2.0 morph target delta buffers aligned 1:1 with [`ImportedPrimitive::mesh`] vertices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedMorphTarget {
    /// Morph target name.
    pub name: String,
    /// Per-vertex local position deltas (`POSITION`).
    pub position_deltas: Vec<[f32; 3]>,
    /// Optional per-vertex normal deltas (`NORMAL`; empty if omitted).
    pub normal_deltas: Vec<[f32; 3]>,
}

impl ImportedMorphTarget {
    /// Creates a morph target from `name` and per-vertex `position_deltas`.
    pub fn new(name: impl Into<String>, position_deltas: Vec<[f32; 3]>) -> Self {
        Self {
            name: name.into(),
            position_deltas,
            normal_deltas: Vec::new(),
        }
    }

    /// Attaches per-vertex `normal_deltas`.
    #[must_use]
    pub fn with_normal_deltas(mut self, normal_deltas: Vec<[f32; 3]>) -> Self {
        self.normal_deltas = normal_deltas;
        self
    }
}

/// Decoded glTF 2.0 triangle primitive chunk (`<= 65535` vertices) with aligned skinning and morph attributes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedPrimitive {
    /// Indexed triangle mesh (`u16` indices). A `TEXCOORD_1` set is kept as its
    /// [`MeshData::lightmap_uvs`].
    pub mesh: MeshData,
    /// Optional index into [`GltfAsset::materials`].
    pub material: Option<usize>,
    /// Optional 4-bone joint indices per vertex (`JOINTS_0`, empty when unskinned).
    pub skin_joints: Vec<[u16; 4]>,
    /// Optional normalized 4-bone skin weights per vertex (`WEIGHTS_0`, empty when unskinned).
    pub skin_weights: Vec<[f32; 4]>,
    /// Morph target delta arrays aligned 1:1 with `mesh.vertices`.
    pub morph_targets: Vec<ImportedMorphTarget>,
}

/// Decoded glTF 2.0 mesh containing `u16`-safe [`ImportedPrimitive`] chunks and default morph weights.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedMesh {
    /// Optional mesh name.
    pub name: String,
    /// Decoded triangle primitives (including split chunks for `> 65535`-vertex primitives).
    pub primitives: Vec<ImportedPrimitive>,
    /// Default morph target weights declared on the mesh.
    pub weights: Vec<f32>,
}

/// Decoded glTF 2.0 scene-graph node (`matrix` or TRS `Transform`, children, mesh, skin, and morph weights).
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedNode {
    /// Optional node name.
    pub name: String,
    /// Local transform decomposed from `matrix` or `translation`/`rotation`/`scale`.
    pub transform: Transform,
    /// Child node indices into [`GltfAsset::nodes`].
    pub children: Vec<usize>,
    /// Optional mesh index into [`GltfAsset::meshes`].
    pub mesh: Option<usize>,
    /// Optional skin index into [`GltfAsset::skins`].
    pub skin: Option<usize>,
    /// Optional node-level initial morph target weights overriding [`ImportedMesh::weights`].
    pub weights: Vec<f32>,
}

impl Default for ImportedNode {
    fn default() -> Self {
        Self::new("", Transform::IDENTITY)
    }
}

impl ImportedNode {
    /// Creates a node with `name` and local `transform`.
    pub fn new(name: impl Into<String>, transform: Transform) -> Self {
        Self {
            name: name.into(),
            transform,
            children: Vec::new(),
            mesh: None,
            skin: None,
            weights: Vec::new(),
        }
    }

    /// Attaches a mesh index.
    #[inline]
    #[must_use]
    pub const fn with_mesh(mut self, mesh: usize) -> Self {
        self.mesh = Some(mesh);
        self
    }

    /// Attaches a skin index.
    #[inline]
    #[must_use]
    pub const fn with_skin(mut self, skin: usize) -> Self {
        self.skin = Some(skin);
        self
    }

    /// Sets child node indices.
    #[must_use]
    pub fn with_children(mut self, children: Vec<usize>) -> Self {
        self.children = children;
        self
    }

    /// Sets node-level initial morph target weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f32>) -> Self {
        self.weights = weights;
        self
    }
}

/// Decoded glTF 2.0 scene listing root node indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportedScene {
    /// Optional scene name.
    pub name: String,
    /// Root node indices into [`GltfAsset::nodes`].
    pub nodes: Vec<usize>,
}

/// Decoded glTF 2.0 skeletal skin binding joint nodes to inverse bind matrices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedSkin {
    /// Optional skin name.
    pub name: String,
    /// Optional skeleton root node index in [`GltfAsset::nodes`].
    pub skeleton: Option<usize>,
    /// Joint node indices in [`GltfAsset::nodes`].
    pub joints: Vec<usize>,
    /// Per-joint inverse bind matrices (`joints.len()` entries, defaulting to [`Mat4::IDENTITY`]).
    pub inverse_bind_matrices: Vec<Mat4>,
}

impl ImportedSkin {
    /// Creates a skin from joint node indices and inverse bind matrices (padding missing entries with [`Mat4::IDENTITY`]).
    pub fn new(
        name: impl Into<String>,
        joints: Vec<usize>,
        mut inverse_bind_matrices: Vec<Mat4>,
    ) -> Self {
        inverse_bind_matrices.resize(joints.len(), Mat4::IDENTITY);
        Self {
            name: name.into(),
            skeleton: None,
            joints,
            inverse_bind_matrices,
        }
    }

    /// Sets the optional skeleton root node index.
    #[inline]
    #[must_use]
    pub const fn with_skeleton(mut self, skeleton: usize) -> Self {
        self.skeleton = Some(skeleton);
        self
    }
}

/// Target node property animated by an [`ImportedAnimationChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportedChannelProperty {
    /// Node local translation (`VEC3` `[x, y, z]`).
    Translation,
    /// Node local quaternion rotation (`VEC4` `[x, y, z, w]`).
    Rotation,
    /// Node local scale (`VEC3` `[x, y, z]`).
    Scale,
    /// Morph target blend weights (`SCALAR` × target count).
    MorphWeights,
}

/// Keyframe interpolation algorithm declared on a glTF 2.0 animation sampler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImportedInterpolation {
    /// Stepwise constant hold (`"STEP"`).
    Step,
    /// Linear (or spherical linear for quaternions) interpolation (`"LINEAR"`).
    #[default]
    Linear,
    /// Cubic Hermite spline with `[in_tangent, value, out_tangent]` triplets (`"CUBICSPLINE"`).
    CubicSpline,
}

/// One decoded keyframe channel targeting a glTF node property.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedAnimationChannel {
    /// Target node index in [`GltfAsset::nodes`].
    pub target_node: usize,
    /// Animated property (`Translation`, `Rotation`, `Scale`, or `MorphWeights`).
    pub property: ImportedChannelProperty,
    /// Sampler interpolation mode.
    pub interpolation: ImportedInterpolation,
    /// Monotonically increasing keyframe timestamps in seconds.
    pub times: Vec<f32>,
    /// Flattened keyframe output floats (`3` per keyframe for `Translation`/`Scale`, `4` for
    /// `Rotation`, `target_count` for `MorphWeights`; `3×` those counts for `CubicSpline`).
    pub values: Vec<f32>,
}

impl ImportedAnimationChannel {
    /// Creates an animation channel.
    pub fn new(
        target_node: usize,
        property: ImportedChannelProperty,
        interpolation: ImportedInterpolation,
        times: Vec<f32>,
        values: Vec<f32>,
    ) -> Self {
        Self {
            target_node,
            property,
            interpolation,
            times,
            values,
        }
    }
}

/// Decoded glTF 2.0 animation clip containing keyframe channels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportedAnimation {
    /// Optional animation name.
    pub name: String,
    /// Decoded keyframe channels.
    pub channels: Vec<ImportedAnimationChannel>,
}

impl ImportedAnimation {
    /// Creates an animation clip from `name` and `channels`.
    pub fn new(name: impl Into<String>, channels: Vec<ImportedAnimationChannel>) -> Self {
        Self {
            name: name.into(),
            channels,
        }
    }
}

/// Result of instantiating a [`GltfAsset`] into a Relic [`crate::Scene`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GltfSceneInstance {
    /// Scene-graph root [`NodeId`]s spawned for the instantiated glTF scene.
    pub root_nodes: Vec<NodeId>,
    /// Mapping from glTF node index (`0..asset.nodes.len()`) to its spawned [`NodeId`].
    pub node_map: Vec<Option<NodeId>>,
    /// Mapping from glTF texture index (`0..asset.textures.len()`) to its registered [`TextureId`].
    pub textures: Vec<Option<TextureId>>,
}

/// Result of instantiating a rigged, morphed, and animated [`GltfAsset`] into a [`crate::Scene`]
/// and [`crate::AnimationMixer`] via [`GltfAsset::instantiate_animated_into`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GltfAnimatedInstance {
    /// Spawned scene root [`NodeId`]s, glTF-to-scene node table, and registered [`TextureId`]s.
    pub scene: GltfSceneInstance,
    /// [`ClipId`] handles registered in the [`crate::AnimationMixer`] (1:1 with
    /// [`GltfAsset::animations`]).
    pub clips: Vec<ClipId>,
    /// Scene [`NodeId`]s onto which [`crate::SkinnedMesh`] primitives were spawned.
    pub skinned_nodes: Vec<NodeId>,
}

/// Complete decoded glTF 2.0 / GLB asset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfAsset {
    /// Decoded image sources.
    pub images: Vec<ImportedImage>,
    /// Decoded texture + sampler descriptors.
    pub textures: Vec<ImportedTexture>,
    /// Decoded PBR metallic-roughness materials.
    pub materials: Vec<ImportedMaterial>,
    /// Decoded meshes and `u16`-safe primitives.
    pub meshes: Vec<ImportedMesh>,
    /// Decoded hierarchy nodes.
    pub nodes: Vec<ImportedNode>,
    /// Decoded scene root lists.
    pub scenes: Vec<ImportedScene>,
    /// Active default scene index in [`Self::scenes`].
    pub default_scene: Option<usize>,
    /// Decoded skeletal skins.
    pub skins: Vec<ImportedSkin>,
    /// Decoded keyframe animation clips.
    pub animations: Vec<ImportedAnimation>,
}
