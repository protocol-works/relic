//! High-level Three.js-style [`Scene`], [`Group`], [`Mesh`], [`SkinnedMesh`], [`Sprite`],
//! [`LineSegments`], [`Points`], and [`RibbonCurve`] containers built on [`SceneGraph`].

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat4, Vec3, Vec4};

use crate::area_light::{DiscAreaLight, RectAreaLight, TubeAreaLight};
use crate::atmosphere::AtmosphereConfig;
#[cfg(feature = "audio-reactive")]
use crate::audio_spectrum::AudioSpectrum;
use crate::camera::{Camera, Ray};
use crate::caustics::{CausticConfig, CausticEmitter};
#[cfg(feature = "volumetric-clouds")]
use crate::clouds::VolumetricCloudConfig;
use crate::color::{hex_rgb, srgb_to_linear};
use crate::color_hook::ColorHookValues;
#[cfg(feature = "dust-motes")]
use crate::dust_motes::DustMotesConfig;
#[cfg(feature = "dynamic-gi")]
use crate::dynamic_gi::DynamicGiConfig;
use crate::environment::EnvironmentConfig;
#[cfg(feature = "grass-blades")]
use crate::grass::GrassFieldConfig;
use crate::irradiance_volume::IrradianceVolume;
use crate::lod::{Lod, LodEntry};
use crate::material::{
    AmbientLight, DirectionalLight, Fog, HemisphereLight, PointLight, ShaderMaterial, SpotLight,
    StandardMaterial,
};
use crate::raycast::{Collider, ColliderShape, RayHit, Raycaster};
use crate::restir_di::RestirDiConfig;
use crate::scene::stamp::Stamped;
use crate::scene::{NodeId, SceneGraph, Transform};
use crate::skin::{
    SkinnedMesh, SkinnedMeshEntry, compute_morph_max_deltas, first_morph_generation,
};
#[cfg(feature = "terrain-clipmaps")]
use crate::terrain::TerrainConfig;
use crate::texture::{Texture2D, TextureId};
use crate::view::Key3d;
#[cfg(feature = "virtual-shadows")]
use crate::virtual_shadows::VirtualShadowConfig;
#[cfg(feature = "volumetric-fog")]
use crate::volumetric_fog::{FogVolume, VolumetricFogConfig};
#[cfg(feature = "foliage-wind")]
use crate::wind::WindConfig;

/// Handle to a transform group node in a [`Scene`] (alias for [`NodeId`]).
pub type Group = NodeId;

mod bounds;
mod decal;
mod identity;
mod instanced;
mod keyed;
mod lights;
mod mesh;
#[cfg(feature = "meshlets")]
mod meshlet;
mod occlusion;
mod offscreen;
mod pick_tlas;
mod primitives;
mod query;
mod vat;
mod water;

pub use instanced::{BatchedMeshEntry, InstancedMeshEntry};
use keyed::NodeAttachment;
pub use keyed::NodeMut;
pub use mesh::{Mesh, MeshEntry};
#[cfg(feature = "wide-lines")]
pub use primitives::LineGlow;
pub use primitives::{
    LineEntry, LineSegments, LineVertexData, Points, PointsEntry, PointsMaterial, RibbonCurve,
    Sprite, SpriteEntry,
};
pub use query::AnchorProjection;
use query::{
    apply_morph_weights_update, is_mesh_entry_opaque, is_node_or_descendant,
    pierces_local_aabb_within, push_geometry_collider, raycast_geometry_entry_within,
    raycast_morphed_mesh_entry,
};
pub use vat::{VatMesh, VatMeshEntry, VatSource};

/// A Three.js-style 3D scene: hierarchical [`SceneGraph`], [`Mesh`] / [`Sprite`] /
/// [`LineSegments`] / [`Points`] attachments, [`RibbonCurve`]s, [`Texture2D`] arena, lights
/// ([`AmbientLight`], [`HemisphereLight`], [`DirectionalLight`]s, [`PointLight`]s, [`SpotLight`]s,
/// [`RectAreaLight`]s, [`DiscAreaLight`]s, [`TubeAreaLight`]s), and optional [`Fog`].
#[derive(Clone, Debug)]
pub struct Scene {
    /// See [`Self::id`].
    id: u64,
    graph: SceneGraph,
    meshes: Stamped<Vec<MeshEntry>>,
    pub(crate) instanced_meshes: Vec<InstancedMeshEntry>,
    pub(crate) batched_meshes: Vec<BatchedMeshEntry>,
    skinned_meshes: Vec<SkinnedMeshEntry>,
    vat_meshes: Vec<VatMeshEntry>,
    #[cfg(feature = "meshlets")]
    pub(crate) meshlet_meshes: Vec<crate::meshlet::MeshletMeshEntry>,
    lods: Vec<LodEntry>,
    sprites: Vec<SpriteEntry>,
    lines: Vec<LineEntry>,
    points: Vec<PointsEntry>,
    ribbons: Vec<RibbonCurve>,
    decals: Vec<crate::decal::DecalEntry>,
    textures: Vec<Texture2D>,
    extra_directional_lights: Vec<DirectionalLight>,
    point_lights: Vec<PointLight>,
    #[cfg(feature = "dynamic-bounce")]
    pub(crate) dynamic_bounce_lights: Vec<PointLight>,
    spot_lights: Vec<SpotLight>,
    rect_area_lights: Vec<RectAreaLight>,
    disc_area_lights: Vec<DiscAreaLight>,
    tube_area_lights: Vec<TubeAreaLight>,
    outlined_nodes: Vec<NodeId>,
    pub(crate) node_outlined_gen: Vec<Option<u32>>,
    pub(crate) offscreen: offscreen::OffscreenViews,
    /// Bumped whenever line or point data may have changed: see [`Self::primitives_revision`].
    primitives_revision: u64,
    /// Bumped whenever mesh topology/list/morph state invalidates [`Self::mesh_pick_tlas`].
    pub(crate) meshes_tlas_revision: u64,
    /// Memoized answer to [`Self::has_transmissive_materials`].
    pub(crate) has_transmissive_materials: std::sync::OnceLock<bool>,
    /// Lazily built, buffer-recycling top-level AABB BVH over [`Self::meshes`] for fast picking
    /// and anchor occlusion.
    pub(crate) mesh_pick_tlas: pick_tlas::MeshPickTlasSlot,
    pub(crate) key_to_node: HashMap<Key3d, NodeId>,
    pub(crate) node_to_key: Vec<Option<Key3d>>,
    pub(crate) node_attachments: Vec<Option<NodeAttachment>>,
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
    /// Values for the renderer's colour hook. `None`: the hook leaves this scene alone.
    pub color_hook: Option<ColorHookValues>,
    /// What a view is cleared to (**linear** RGB), if not [`Self::background`]. Never recoloured by
    /// a colour hook.
    pub clear_color: Option<[f32; 3]>,
    /// Optional baked light for meshes that have no [`crate::Lightmap`].
    pub irradiance_volume: Option<IrradianceVolume>,
    /// Optional HDR equirectangular environment map for Image-Based Lighting (IBL) and skybox rendering.
    pub environment: Option<EnvironmentConfig>,
    /// Optional analytical Rayleigh + Mie procedural sky dome and synthesized IBL environment
    /// driven by [`Self::directional_light`].
    pub atmosphere: Option<AtmosphereConfig>,
    /// Studio specular / environment reflection multiplier (`1.0` = default).
    pub environment_intensity: f32,
    /// Built-in cool studio counter-fill and grazing Fresnel rim multiplier (`1.0` = default,
    /// decoupled from [`Self::environment_intensity`]; `0.0` disables studio fill/rim for natural
    /// exterior or golden-hour lighting while keeping HDR/IBL reflections active).
    pub studio_fill_intensity: f32,
    /// Enables Turquin multi-scattering GGX energy compensation so rough metals and dielectrics
    /// preserve energy instead of darkening (default `true`).
    pub multi_scattering_ggx: bool,
    /// Edge bevel highlight on box geometries (`0.0` disables; default `0.14`).
    pub box_bevel: f32,
    /// Animation time in seconds passed to animated shaders (such as ribbon pulses and custom WGSL).
    pub time: f32,
    /// Global wind field for GPU vertex-shader foliage sway (default calm: `strength == 0.0`).
    #[cfg(feature = "foliage-wind")]
    pub wind: WindConfig,
    /// Optional procedural volumetric sky cloud layer (`--features volumetric-clouds`).
    #[cfg(feature = "volumetric-clouds")]
    pub volumetric_clouds: Option<VolumetricCloudConfig>,
    /// Optional 64-bin audio spectrum and energy bands (`--features audio-reactive`).
    #[cfg(feature = "audio-reactive")]
    pub audio_spectrum: Option<AudioSpectrum>,
    /// Optional GPU Geometry Clipmaps / CDLOD terrain (`--features terrain-clipmaps`).
    #[cfg(feature = "terrain-clipmaps")]
    pub terrain: Option<TerrainConfig>,
    /// Optional GPU instanced analytical Cubic-Bezier grass blades (`--features grass-blades`).
    #[cfg(feature = "grass-blades")]
    pub grass: Option<GrassFieldConfig>,
    /// Optional GPU instanced illuminated volumetric dust motes (`--features dust-motes`).
    #[cfg(feature = "dust-motes")]
    pub dust_motes: Option<DustMotesConfig>,
    /// Optional 3D froxel volumetric fog configuration (`--features volumetric-fog`).
    #[cfg(feature = "volumetric-fog")]
    pub volumetric_fog: Option<VolumetricFogConfig>,
    /// Local world-space box/sphere fog and mist volumes (`--features volumetric-fog`).
    #[cfg(feature = "volumetric-fog")]
    pub(crate) fog_volumes: Vec<FogVolume>,
    /// Optional dynamic world-space DDGI-lite irradiance probe GI (`--features dynamic-gi`).
    #[cfg(feature = "dynamic-gi")]
    pub dynamic_gi: Option<DynamicGiConfig>,
    /// Optional demand-paged clipmap Virtual Shadow Maps (`--features virtual-shadows`).
    #[cfg(feature = "virtual-shadows")]
    pub virtual_shadows: Option<VirtualShadowConfig>,
    /// Optional Spatiotemporal Reservoir Resampling Direct Illumination (`RestirDiPass`,
    /// up to 2,048 dynamic lights in `O(1)` per pixel).
    pub restir_di: Option<RestirDiConfig>,
    /// Optional real-time spectral dispersion caustics configuration.
    pub caustics: Option<CausticConfig>,
    /// Registered refractive glass spheres, biconvex lenses, prisms, and water caustic emitters.
    pub(crate) caustic_emitters: Vec<CausticEmitter>,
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
            id: identity::next_scene_id(),
            graph: SceneGraph::new(),
            meshes: Stamped::default(),
            instanced_meshes: Vec::new(),
            batched_meshes: Vec::new(),
            skinned_meshes: Vec::new(),
            vat_meshes: Vec::new(),
            #[cfg(feature = "meshlets")]
            meshlet_meshes: Vec::new(),
            lods: Vec::new(),
            sprites: Vec::new(),
            lines: Vec::new(),
            points: Vec::new(),
            ribbons: Vec::new(),
            decals: Vec::new(),
            textures: Vec::new(),
            extra_directional_lights: Vec::new(),
            point_lights: Vec::new(),
            #[cfg(feature = "dynamic-bounce")]
            dynamic_bounce_lights: Vec::new(),
            spot_lights: Vec::new(),
            rect_area_lights: Vec::new(),
            disc_area_lights: Vec::new(),
            tube_area_lights: Vec::new(),
            outlined_nodes: Vec::new(),
            node_outlined_gen: Vec::new(),
            offscreen: offscreen::OffscreenViews::default(),
            primitives_revision: 0,
            meshes_tlas_revision: 1,
            has_transmissive_materials: std::sync::OnceLock::from(false),
            mesh_pick_tlas: pick_tlas::MeshPickTlasSlot::new(),
            key_to_node: HashMap::new(),
            node_to_key: Vec::new(),
            node_attachments: Vec::new(),
            background: srgb_to_linear(hex_rgb(0x07080b)),
            ambient_light: AmbientLight::default(),
            hemisphere_light: None,
            directional_light: DirectionalLight::default(),
            fog: None,
            color_hook: None,
            clear_color: None,
            irradiance_volume: None,
            environment: None,
            atmosphere: None,
            environment_intensity: 1.0,
            studio_fill_intensity: 1.0,
            multi_scattering_ggx: true,
            box_bevel: 0.14,
            time: 0.0,
            #[cfg(feature = "foliage-wind")]
            wind: WindConfig::default(),
            #[cfg(feature = "volumetric-clouds")]
            volumetric_clouds: None,
            #[cfg(feature = "audio-reactive")]
            audio_spectrum: None,
            #[cfg(feature = "terrain-clipmaps")]
            terrain: None,
            #[cfg(feature = "grass-blades")]
            grass: None,
            #[cfg(feature = "dust-motes")]
            dust_motes: None,
            #[cfg(feature = "volumetric-fog")]
            volumetric_fog: None,
            #[cfg(feature = "volumetric-fog")]
            fog_volumes: Vec::new(),
            #[cfg(feature = "dynamic-gi")]
            dynamic_gi: None,
            #[cfg(feature = "virtual-shadows")]
            virtual_shadows: None,
            restir_di: None,
            caustics: None,
            caustic_emitters: Vec::new(),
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

    /// Hands `values` to the renderer's colour hook. Does nothing unless the renderer has a hook.
    #[must_use]
    pub fn with_color_hook_values(mut self, values: ColorHookValues) -> Self {
        self.color_hook = Some(values);
        self
    }

    /// Lights the meshes that have no [`crate::Lightmap`] with the baked probes of `volume`.
    #[must_use]
    pub fn with_irradiance_volume(mut self, volume: IrradianceVolume) -> Self {
        self.irradiance_volume = Some(volume);
        self
    }

    /// Configures an HDR equirectangular [`EnvironmentConfig`] (or [`crate::EnvironmentMap`]) for
    /// Image-Based Lighting (IBL) and skybox rendering.
    #[must_use]
    pub fn with_environment(mut self, env: impl Into<EnvironmentConfig>) -> Self {
        self.environment = Some(env.into());
        self
    }

    /// Sets or clears (`None`) the scene's HDR [`EnvironmentConfig`].
    pub fn set_environment(&mut self, env: Option<EnvironmentConfig>) {
        self.environment = env;
    }

    /// Active HDR [`EnvironmentConfig`], if configured.
    #[inline]
    pub fn environment(&self) -> Option<&EnvironmentConfig> {
        self.environment.as_ref()
    }

    /// Configures an analytical Rayleigh + Mie [`AtmosphereConfig`] driven by
    /// [`Self::directional_light`] for procedural sky-dome rendering and cached PMREM/IBL
    /// reflections (active when no explicit HDRI skybox overrides it).
    #[must_use]
    pub fn with_atmosphere(mut self, atmosphere: AtmosphereConfig) -> Self {
        self.atmosphere = Some(atmosphere);
        self
    }

    /// Sets or clears (`None`) the scene's procedural [`AtmosphereConfig`].
    pub fn set_atmosphere(&mut self, atmosphere: Option<AtmosphereConfig>) {
        self.atmosphere = atmosphere;
    }

    /// Active procedural [`AtmosphereConfig`], if configured.
    #[inline]
    pub fn atmosphere(&self) -> Option<&AtmosphereConfig> {
        self.atmosphere.as_ref()
    }

    /// Sets studio environment specular / reflection intensity (`1.0` = default).
    #[must_use]
    pub fn with_environment_intensity(mut self, intensity: f32) -> Self {
        self.environment_intensity = intensity.max(0.0);
        self
    }

    /// Enables or disables Turquin multi-scattering GGX energy compensation (default `true`).
    #[must_use]
    pub fn with_multi_scattering_ggx(mut self, enabled: bool) -> Self {
        self.multi_scattering_ggx = enabled;
        self
    }

    /// Sets the built-in studio counter-fill and grazing Fresnel rim intensity (`1.0` = default,
    /// `0.0` disables studio fill/rim independently of [`Self::environment_intensity`]).
    #[must_use]
    pub fn with_studio_fill_intensity(mut self, intensity: f32) -> Self {
        self.studio_fill_intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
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
        self.invalidate_mesh_pick_tlas();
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

    /// Asks `release` about every texture, releases the pixels ([`Texture2D::release_pixels`]) of
    /// those it says yes to, and returns how many bytes of pixels this scene let go of. A texture
    /// that was released before is asked about too: renderers call this for textures they keep a
    /// copy of, and each of several has to know which those are.
    pub fn release_texture_pixels(&mut self, mut release: impl FnMut(&Texture2D) -> bool) -> u64 {
        let mut bytes = 0;
        for texture in &mut self.textures {
            if release(texture) && texture.has_pixels() {
                bytes += (texture.allocations())
                    .map(|(_, size)| size as u64)
                    .sum::<u64>();
                texture.release_pixels();
            }
        }
        bytes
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

    #[inline]
    pub(crate) fn note_added_material(&mut self, material: &StandardMaterial) {
        if material.transmission > 0.0 {
            self.has_transmissive_materials = std::sync::OnceLock::from(true);
        }
    }

    #[inline]
    pub(crate) fn invalidate_transmissive_materials(&mut self) {
        let _ = self.has_transmissive_materials.take();
    }

    #[inline]
    pub(crate) fn invalidate_mesh_pick_tlas(&mut self) {
        self.meshes_tlas_revision = self.meshes_tlas_revision.wrapping_add(1);
    }

    pub(crate) fn attach_mesh_on_node(&mut self, node: NodeId, mut mesh: Mesh) {
        self.invalidate_mesh_pick_tlas();
        self.note_added_material(&mesh.material);
        if !mesh.morph_targets.is_empty() {
            mesh.morph_weights.resize(mesh.morph_targets.len(), 0.0);
        }
        let morph_generation = first_morph_generation(&mesh.morph_targets);
        let morph_max_deltas = compute_morph_max_deltas(&mesh.morph_targets);
        let idx = self.meshes.len();
        self.meshes.push(MeshEntry {
            node,
            geometry: mesh.geometry,
            material: mesh.material,
            shader: mesh.shader,
            morph_targets: mesh.morph_targets,
            morph_weights: mesh.morph_weights,
            morph_generation,
            pickable: mesh.pickable,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            frustum_culled: mesh.frustum_culled,
            reflect_in_mirrors: mesh.reflect_in_mirrors,
            env_probe: mesh.env_probe,
            lightmap: mesh.lightmap,
            morph_max_deltas,
        });
        self.set_node_attachment(node, Some(NodeAttachment::Mesh(idx)));
    }

    /// Removes `id` and all of its descendants from the scene graph along with any attached
    /// [`MeshEntry`], [`SkinnedMeshEntry`], [`VatMeshEntry`], [`LodEntry`], [`SpriteEntry`],
    /// [`LineEntry`], [`PointsEntry`], selection outline entries, and [`Key3d`] bindings.
    ///
    /// Returns `false` if `id` is unknown or was already removed.
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        if self.graph.node(id).is_none() {
            return false;
        }
        if !self.graph.has_children(id) {
            return self.remove_single_node_inner(id);
        }
        let subtree = self.graph.subtree_nodes(id);
        for nid in subtree.into_iter().rev() {
            self.remove_single_node_inner(nid);
        }
        true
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

    pub(crate) fn attach_skinned_mesh_on_node(&mut self, node: NodeId, mesh: SkinnedMesh) {
        self.note_added_material(&mesh.material);
        let idx = self.skinned_meshes.len();
        self.skinned_meshes
            .push(SkinnedMeshEntry::from_skinned(node, mesh));
        self.set_node_attachment(node, Some(NodeAttachment::SkinnedMesh(idx)));
    }

    /// Registered skinned meshes.
    pub fn skinned_meshes(&self) -> &[SkinnedMeshEntry] {
        &self.skinned_meshes
    }

    /// Looks up the [`SkinnedMeshEntry`] attached to `id` in `O(1)`.
    pub fn skinned_mesh(&self, id: NodeId) -> Option<&SkinnedMeshEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::SkinnedMesh(i)) => self.skinned_meshes.get(i),
            _ => None,
        }
    }

    /// Mutable access to the [`SkinnedMeshEntry`] attached to `id` in `O(1)`.
    pub fn skinned_mesh_mut(&mut self, id: NodeId) -> Option<&mut SkinnedMeshEntry> {
        self.invalidate_transmissive_materials();
        match self.node_attachment(id) {
            Some(NodeAttachment::SkinnedMesh(i)) => self.skinned_meshes.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`SkinnedMeshEntry`] attachments (preserving vector capacity).
    pub fn clear_skinned_meshes(&mut self) {
        if !self.skinned_meshes.is_empty() {
            self.invalidate_transmissive_materials();
        }
        for s in &self.skinned_meshes {
            if let Some(slot) = self.node_attachments.get_mut(s.node.index()) {
                *slot = None;
            }
        }
        self.skinned_meshes.clear();
    }

    /// Adds a root zero-compute [`VatMesh`] and returns its [`NodeId`].
    pub fn add_vat_mesh(&mut self, mesh: VatMesh) -> NodeId {
        self.push_vat_mesh_entry(None, mesh)
    }

    /// Adds a zero-compute [`VatMesh`] as a child of `parent` and returns its [`NodeId`].
    pub fn add_vat_mesh_to(&mut self, parent: Group, mesh: VatMesh) -> NodeId {
        self.push_vat_mesh_entry(Some(parent), mesh)
    }

    fn push_vat_mesh_entry(&mut self, parent: Option<Group>, mesh: VatMesh) -> NodeId {
        let node = match parent {
            Some(p) => self.graph.add_child(p, &mesh.name, mesh.transform),
            None => self.graph.add_root(&mesh.name, mesh.transform),
        };
        if mesh.outlined {
            self.add_outlined_node(node);
        }
        let idx = self.vat_meshes.len();
        self.vat_meshes.push(VatMeshEntry {
            node,
            source: mesh.source,
            subdivision: mesh.subdivision.clamp(1, 4),
            material: mesh.material,
            double_sided: mesh.double_sided,
            pickable: mesh.pickable,
            cast_shadow: mesh.cast_shadow,
            receive_shadow: mesh.receive_shadow,
            frustum_culled: mesh.frustum_culled,
            reflect_in_mirrors: mesh.reflect_in_mirrors,
            outlined: mesh.outlined,
            lightmap: mesh.lightmap,
            lightmap_uvs: mesh.lightmap_uvs,
        });
        self.set_node_attachment(node, Some(NodeAttachment::VatMesh(idx)));
        node
    }

    /// Registered zero-compute [`VatMeshEntry`] surfaces.
    pub fn vat_meshes(&self) -> &[VatMeshEntry] {
        &self.vat_meshes
    }

    /// Looks up the [`VatMeshEntry`] attached to `id` in `O(1)`.
    pub fn vat_mesh(&self, id: NodeId) -> Option<&VatMeshEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::VatMesh(i)) => self.vat_meshes.get(i),
            _ => None,
        }
    }

    /// Mutable access to the [`VatMeshEntry`] attached to `id` in `O(1)`.
    pub fn vat_mesh_mut(&mut self, id: NodeId) -> Option<&mut VatMeshEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::VatMesh(i)) => self.vat_meshes.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`VatMeshEntry`] attachments (preserving vector capacity).
    pub fn clear_vat_meshes(&mut self) {
        for v in &self.vat_meshes {
            if let Some(slot) = self.node_attachments.get_mut(v.node.index()) {
                *slot = None;
            }
        }
        self.vat_meshes.clear();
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
        self.note_added_material(&lod.material);
        let node = match parent {
            Some(p) => self.graph.add_child(p, &lod.name, lod.transform),
            None => self.graph.add_root(&lod.name, lod.transform),
        };
        let idx = self.lods.len();
        self.lods.push(lod.into_entry(node));
        self.set_node_attachment(node, Some(NodeAttachment::Lod(idx)));
        node
    }

    /// Registered multi-resolution [`LodEntry`] objects.
    pub fn lods(&self) -> &[LodEntry] {
        &self.lods
    }

    /// Looks up the [`LodEntry`] attached to `id` in `O(1)`.
    pub fn lod(&self, id: NodeId) -> Option<&LodEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::Lod(i)) => self.lods.get(i),
            _ => None,
        }
    }

    /// Mutable access to the [`LodEntry`] attached to `id` in `O(1)`.
    pub fn lod_mut(&mut self, id: NodeId) -> Option<&mut LodEntry> {
        self.invalidate_transmissive_materials();
        match self.node_attachment(id) {
            Some(NodeAttachment::Lod(i)) => self.lods.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`LodEntry`] attachments (preserving vector capacity).
    pub fn clear_lods(&mut self) {
        if !self.lods.is_empty() {
            self.invalidate_transmissive_materials();
        }
        for l in &self.lods {
            if let Some(slot) = self.node_attachments.get_mut(l.node.index()) {
                *slot = None;
            }
        }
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
        let idx = self.sprites.len();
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
            probe_light: sprite.probe_light,
        });
        self.set_node_attachment(node, Some(NodeAttachment::Sprite(idx)));
        node
    }

    /// Registered sprites.
    pub fn sprites(&self) -> &[SpriteEntry] {
        &self.sprites
    }

    /// Mutable access to the [`SpriteEntry`] attached to `id` in `O(1)`.
    pub fn sprite_mut(&mut self, id: NodeId) -> Option<&mut SpriteEntry> {
        match self.node_attachment(id) {
            Some(NodeAttachment::Sprite(i)) => self.sprites.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`SpriteEntry`] attachments (preserving vector capacity).
    pub fn clear_sprites(&mut self) {
        for s in &self.sprites {
            if let Some(slot) = self.node_attachments.get_mut(s.node.index()) {
                *slot = None;
            }
        }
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
        self.touch_primitives();
        let idx = self.lines.len();
        self.lines.push(LineEntry {
            node,
            vertices: lines.vertices,
            blend_mode: lines.blend_mode,
            depth_write: lines.depth_write,
            #[cfg(feature = "wide-lines")]
            width: lines.width,
            #[cfg(feature = "wide-lines")]
            width_world: lines.width_world,
            #[cfg(feature = "wide-lines")]
            emissive: lines.emissive,
            #[cfg(feature = "wide-lines")]
            glow: lines.glow,
        });
        self.set_node_attachment(node, Some(NodeAttachment::Lines(idx)));
        node
    }

    /// Registered line-segment sets.
    pub fn lines(&self) -> &[LineEntry] {
        &self.lines
    }

    /// Mutable access to the [`LineEntry`] attached to `id` in `O(1)`. Counts as a change to
    /// its data ([`Self::primitives_revision`]).
    pub fn lines_mut(&mut self, id: NodeId) -> Option<&mut LineEntry> {
        self.touch_primitives();
        match self.node_attachment(id) {
            Some(NodeAttachment::Lines(i)) => self.lines.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`LineEntry`] attachments (preserving vector capacity).
    pub fn clear_lines(&mut self) {
        for l in &self.lines {
            if let Some(slot) = self.node_attachments.get_mut(l.node.index()) {
                *slot = None;
            }
        }
        self.touch_primitives();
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
        self.touch_primitives();
        let idx = self.points.len();
        self.points.push(PointsEntry {
            node,
            positions: points.positions,
            colors: points.colors,
            sizes: points.sizes,
            material: points.material,
        });
        self.set_node_attachment(node, Some(NodeAttachment::Points(idx)));
        node
    }

    /// Registered point clouds.
    pub fn points(&self) -> &[PointsEntry] {
        &self.points
    }

    /// Mutable access to the [`PointsEntry`] attached to `id` in `O(1)`. Counts as a change to
    /// its data ([`Self::primitives_revision`]).
    pub fn points_mut(&mut self, id: NodeId) -> Option<&mut PointsEntry> {
        self.touch_primitives();
        match self.node_attachment(id) {
            Some(NodeAttachment::Points(i)) => self.points.get_mut(i),
            _ => None,
        }
    }

    /// Removes all [`PointsEntry`] attachments (preserving vector capacity).
    pub fn clear_points(&mut self) {
        for p in &self.points {
            if let Some(slot) = self.node_attachments.get_mut(p.node.index()) {
                *slot = None;
            }
        }
        self.touch_primitives();
        self.points.clear();
    }

    /// A number that changes whenever the vertex data of [`Self::lines`] or [`Self::points`]
    /// may have changed: an entry added, removed or handed out by [`Self::lines_mut`] /
    /// [`Self::points_mut`], or upserted with different data. Re-upserting identical data, as a
    /// UI sync that restates the scene each redraw does, leaves it. Renderers compare it instead
    /// of every vertex, so a large still cloud costs nothing to check.
    pub fn primitives_revision(&self) -> u64 {
        self.primitives_revision
    }

    pub(crate) fn touch_primitives(&mut self) {
        self.primitives_revision = self.primitives_revision.wrapping_add(1);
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

    /// Names the contents of [`Self::meshes`]. Equal stamps, of any two scenes, mean equal
    /// entries; different stamps only mean that they may differ.
    #[doc(hidden)]
    #[inline]
    pub fn meshes_stamp(&self) -> u64 {
        self.meshes.stamp()
    }

    /// Returns `true` if any registered [`MeshEntry`], [`InstancedMeshEntry`],
    /// [`BatchedMeshEntry`], [`SkinnedMeshEntry`], or [`LodEntry`] has
    /// `material.transmission > 0.0`.
    ///
    /// Memoized after first evaluation (`O(1)` in steady state) and invalidated automatically when
    /// transmissive surfaces are added or materials are mutated.
    pub fn has_transmissive_materials(&self) -> bool {
        *self.has_transmissive_materials.get_or_init(|| {
            self.meshes.iter().any(|m| m.material.transmission > 0.0)
                || self
                    .instanced_meshes
                    .iter()
                    .any(|m| m.mesh.material.transmission > 0.0)
                || self
                    .batched_meshes
                    .iter()
                    .any(|m| m.mesh.material.transmission > 0.0)
                || self
                    .skinned_meshes
                    .iter()
                    .any(|m| m.material.transmission > 0.0)
                || self.lods.iter().any(|l| l.material.transmission > 0.0)
        })
    }

    /// Mutable access to the [`MeshEntry`] attached to `id` in `O(1)`.
    pub fn mesh_mut(&mut self, id: NodeId) -> Option<&mut MeshEntry> {
        self.invalidate_transmissive_materials();
        self.invalidate_mesh_pick_tlas();
        match self.node_attachment(id) {
            Some(NodeAttachment::Mesh(i)) => self.meshes.get_mut(i),
            _ => None,
        }
    }

    /// Registered ribbons.
    pub fn ribbons(&self) -> &[RibbonCurve] {
        &self.ribbons
    }

    /// Mutates a node's local [`Transform`].
    pub fn transform_mut(&mut self, id: NodeId) -> Option<&mut Transform> {
        self.graph.transform_mut(id)
    }

    #[inline]
    pub(crate) fn set_trs_if_changed(
        &mut self,
        id: NodeId,
        position: Option<Vec3>,
        rotation: Option<glam::Quat>,
        scale: Option<Vec3>,
    ) -> bool {
        self.graph.set_trs_if_changed(id, position, rotation, scale)
    }

    /// Sets `id`'s local visibility flag (hiding or showing its whole subtree).
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> bool {
        self.graph.set_visible(id, visible)
    }

    /// Mutates the [`StandardMaterial`] of the surface attached to `id` in `O(1)`.
    pub fn material_mut(&mut self, id: NodeId) -> Option<&mut StandardMaterial> {
        self.invalidate_transmissive_materials();
        self.material_mut_unchecked(id)
    }

    #[inline]
    pub(crate) fn material_mut_unchecked(&mut self, id: NodeId) -> Option<&mut StandardMaterial> {
        match self.node_attachment(id)? {
            NodeAttachment::Mesh(i) => self.meshes.get_mut(i).map(|m| &mut m.material),
            NodeAttachment::SkinnedMesh(i) => {
                self.skinned_meshes.get_mut(i).map(|s| &mut s.material)
            }
            NodeAttachment::VatMesh(i) => self.vat_meshes.get_mut(i).map(|v| &mut v.material),
            #[cfg(feature = "meshlets")]
            NodeAttachment::MeshletMesh(i) => {
                self.meshlet_meshes.get_mut(i).map(|m| &mut m.material)
            }
            NodeAttachment::Lod(i) => self.lods.get_mut(i).map(|l| &mut l.material),
            NodeAttachment::InstancedMesh(i) => self
                .instanced_meshes
                .get_mut(i)
                .map(|e| &mut e.mesh.material),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn replace_node_material(&mut self, id: NodeId, next: StandardMaterial) {
        let trans_changed = if let Some(dst) = self.material_mut_unchecked(id) {
            let changed = (dst.transmission > 0.0) != (next.transmission > 0.0);
            *dst = next;
            changed
        } else {
            false
        };
        if trans_changed {
            self.invalidate_transmissive_materials();
        }
    }

    #[inline]
    pub(crate) fn update_node_wetness(&mut self, id: NodeId, wetness: f32) {
        if let Some(dst) = self.material_mut_unchecked(id) {
            *dst = dst.with_wetness(wetness);
        }
    }

    /// Updates morph-target weights on the [`MeshEntry`] or [`SkinnedMeshEntry`] attached to `id`
    /// in `O(1)`, renewing its `morph_generation` whenever the effective weights change.
    ///
    /// Returns `false` if `id` is neither a mesh nor a skinned mesh.
    pub fn set_morph_weights(&mut self, id: NodeId, weights: &[f32]) -> bool {
        match self.node_attachment(id) {
            Some(NodeAttachment::Mesh(i)) => {
                self.invalidate_mesh_pick_tlas();
                if let Some(m) = self.meshes.get_mut(i) {
                    apply_morph_weights_update(
                        m.morph_targets.len(),
                        &mut m.morph_weights,
                        weights,
                        &mut m.morph_generation,
                    );
                    return true;
                }
                false
            }
            Some(NodeAttachment::SkinnedMesh(i)) => {
                if let Some(s) = self.skinned_meshes.get_mut(i) {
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
            _ => false,
        }
    }

    /// Current morph-target weights on the [`MeshEntry`] or [`SkinnedMeshEntry`] attached to `id`
    /// in `O(1)`.
    pub fn morph_weights(&self, id: NodeId) -> Option<&[f32]> {
        match self.node_attachment(id)? {
            NodeAttachment::Mesh(i) => self.meshes.get(i).map(|m| m.morph_weights.as_slice()),
            NodeAttachment::SkinnedMesh(i) => self
                .skinned_meshes
                .get(i)
                .map(|s| s.morph_weights.as_slice()),
            _ => None,
        }
    }

    /// Mutates the custom [`ShaderMaterial`] of the mesh attached to `id` in `O(1)` (if present).
    pub fn shader_mut(&mut self, id: NodeId) -> Option<&mut ShaderMaterial> {
        match self.node_attachment(id)? {
            NodeAttachment::Mesh(i) => self.meshes.get_mut(i).and_then(|m| m.shader.as_mut()),
            _ => None,
        }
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
        let worlds = self.graph.world_matrices_slice();
        let _ = self.graph.world_visibility_slice();
        let mut caster = Raycaster::new();
        for entry in self.meshes.iter() {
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
            let deformed = skinned.deformed_world_mesh(worlds);
            if !deformed.is_empty() {
                caster.push(Collider::mesh(
                    skinned.node,
                    Arc::new(deformed),
                    Mat4::IDENTITY,
                    skinned.material.double_sided,
                ));
            }
        }

        for vat in &self.vat_meshes {
            if !vat.pickable || !self.graph.world_visible(vat.node) {
                continue;
            }
            if let Some(deformed) = vat.decoded_control_mesh(&self.textures)
                && !deformed.is_empty()
            {
                let world = worlds
                    .get(vat.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                caster.push(Collider::mesh(
                    vat.node,
                    Arc::new(deformed),
                    world,
                    vat.is_double_sided(),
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
        self.pick_within(ray, f32::INFINITY)
    }

    /// Raycasts every visible, pickable object in the scene up to `max_distance` and returns the
    /// nearest exact [`RayHit`].
    ///
    /// Meshes whose bounding-box entry distance exceeds `max_distance` (or the closest hit found
    /// so far) are skipped without running triangle or BVH intersection.
    pub fn pick_within(&self, ray: &Ray, max_distance: f32) -> Option<RayHit<NodeId>> {
        if ray.dir.length_squared() < 1e-12 || max_distance.is_nan() || max_distance < 0.0 {
            return None;
        }
        let worlds = self.graph.world_matrices_slice();
        let _ = self.graph.world_visibility_slice();
        let mut best: Option<RayHit<NodeId>> = None;

        self.pick_meshes_within(worlds, ray, max_distance, &mut best);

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
            let limit = best.map_or(max_distance, |bh| bh.distance.min(max_distance));
            if let Some((distance, normal, uv, face_index)) = raycast_geometry_entry_within(
                geometry,
                world,
                lod.material.double_sided,
                ray,
                limit,
            ) && distance <= max_distance
                && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: lod.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index,
                    instance_id: None,
                });
            }
        }

        for skinned in &self.skinned_meshes {
            if !skinned.pickable || !self.graph.world_visible(skinned.node) {
                continue;
            }
            let limit = best.map_or(max_distance, |bh| bh.distance.min(max_distance));
            if let Some((distance, normal, uv, face_index)) = skinned.raycast_deformed_world(
                worlds,
                ray,
                skinned.material.double_sided,
                limit,
                true,
            ) && distance <= max_distance
                && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: skinned.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index: Some(face_index),
                    instance_id: None,
                });
            }
        }

        for vat in &self.vat_meshes {
            if !vat.pickable || !self.graph.world_visible(vat.node) {
                continue;
            }
            let world = worlds
                .get(vat.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let local_aabb = vat.local_bounds();
            let limit = best.map_or(max_distance, |bh| bh.distance.min(max_distance));
            if !pierces_local_aabb_within(ray, &local_aabb, world, limit) {
                continue;
            }
            let Some(deformed) = vat.decoded_control_mesh(&self.textures) else {
                continue;
            };
            if let Some(hit) =
                deformed.raycast_world_with_aabb(ray, &local_aabb, world, vat.is_double_sided())
                && hit.distance <= max_distance
                && best.is_none_or(|bh| hit.distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: vat.node,
                    distance: hit.distance,
                    point: ray.at(hit.distance),
                    normal: hit.normal,
                    uv: hit.uv,
                    face_index: Some(hit.face_index),
                    instance_id: None,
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
                && distance <= max_distance
                && best.is_none_or(|bh| distance < bh.distance)
            {
                best = Some(RayHit {
                    tag: sprite.node,
                    distance,
                    point: ray.at(distance),
                    normal,
                    uv,
                    face_index,
                    instance_id: None,
                });
            }
        }

        self.pick_instanced(ray, max_distance, &mut best);
        self.pick_batched(ray, max_distance, &mut best);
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

    /// Projects a 3D `world_point` into a `(width, height)` logical pixel viewport through `camera`,
    /// testing whether an opaque, visible, pickable scene surface occludes the line-of-sight from
    /// `camera.eye` before reaching `world_point`.
    ///
    /// Pass `ignore_node: Some(target)` to exclude `target` (and any descendants in its group) from
    /// self-occluding an anchor attached to that object. Returns `None` when `world_point` lies
    /// behind the camera or outside the `0.0..=1.0` clip-space depth range.
    pub fn project_anchor(
        &self,
        camera: &Camera,
        world_point: Vec3,
        width: f32,
        height: f32,
        ignore_node: Option<NodeId>,
    ) -> Option<AnchorProjection> {
        if !world_point.is_finite() || !width.is_finite() || !height.is_finite() {
            return None;
        }
        if width <= 0.0 || height <= 0.0 {
            return None;
        }
        let clip = camera.view_proj() * Vec4::new(world_point.x, world_point.y, world_point.z, 1.0);
        if !clip.is_finite() || clip.w <= 1e-6 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !(0.0..=1.0).contains(&ndc.z) {
            return None;
        }
        let screen = [(ndc.x * 0.5 + 0.5) * width, (0.5 - ndc.y * 0.5) * height];
        let distance = camera.eye.distance(world_point);
        let occluded = self.is_anchor_occluded(camera, world_point, ignore_node);
        Some(AnchorProjection {
            screen,
            ndc_depth: ndc.z,
            distance,
            occluded,
        })
    }

    /// Projects `local_offset` in `node`'s local space into a `(width, height)` logical pixel
    /// viewport through `camera`, automatically ignoring `node` (and its subtree) during
    /// line-of-sight occlusion testing.
    ///
    /// Returns `None` if `node` is unknown or if the projected anchor lies behind the camera or
    /// outside the `0.0..=1.0` depth range.
    pub fn project_node_anchor(
        &self,
        camera: &Camera,
        node: NodeId,
        local_offset: Vec3,
        width: f32,
        height: f32,
    ) -> Option<AnchorProjection> {
        self.graph.node(node)?;
        let world_point = self.world_matrix(node).transform_point3(local_offset);
        self.project_anchor(camera, world_point, width, height, Some(node))
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec2};

    use super::*;
    use crate::camera::PerspectiveCamera;
    use crate::geometry::{
        BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, Geometry, PlaneGeometry,
        SphereGeometry, TorusGeometry,
    };
    use crate::skin::MorphTarget;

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

    /// A renderer that draws two scenes knows their morphed meshes apart by this number alone,
    /// as both count their nodes from the start.
    #[test]
    fn no_two_morphed_meshes_share_a_generation() {
        let cube = crate::geometry::box_mesh(Vec3::ONE);
        let vertex_count = cube.vertices.len();
        let targets = vec![MorphTarget::new("up", vec![[0.0, 1.0, 0.0]; vertex_count])];
        let skinned = crate::skin::SkinnedMesh::new(
            cube,
            vec![[0; 4]; vertex_count],
            vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
            crate::skin::Skeleton::new(Vec::new(), Vec::new()),
            StandardMaterial::gold(),
        )
        .with_morph_targets(targets.clone(), vec![1.0]);
        let morphed = Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold())
            .with_morph_targets(targets, vec![1.0]);

        let mut seen = std::collections::HashSet::new();
        let mut fresh = |scene: &Scene| {
            seen.insert(scene.meshes()[0].morph_generation)
                && seen.insert(scene.skinned_meshes()[0].morph_generation)
        };
        for _ in 0..2 {
            let mut scene = Scene::new();
            for _ in 0..2 {
                let mesh = scene.add_mesh(morphed.clone());
                let skin = scene.add_skinned_mesh(skinned.clone());
                assert!(fresh(&scene), "attached");
                for node in [mesh, skin] {
                    assert!(scene.set_morph_weights(node, &[0.5]));
                }
                assert!(fresh(&scene), "other weights");

                // A clone draws the same until one of the two changes.
                let mut clone = scene.clone();
                let of = |scene: &Scene| scene.meshes()[0].morph_generation;
                assert_eq!(of(&clone), of(&scene));
                for node in [mesh, skin] {
                    assert!(clone.set_morph_weights(node, &[0.25]));
                    assert!(scene.set_morph_weights(node, &[0.75]));
                }
                assert!(fresh(&clone) && fresh(&scene), "a clone that diverged");
                scene.clear();
            }
        }

        let mut plain = Scene::new();
        plain.add_mesh(Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold()));
        assert_eq!(plain.meshes()[0].morph_generation, 0, "nothing to morph");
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
        let at_rest = scene.meshes()[0].morph_generation;
        assert!(scene.meshes()[0].morphed_mesh_data().is_none());

        let stretched_ray = Ray::new(Vec3::new(2.1, 0.0, 5.0), Vec3::NEG_Z);
        assert!(scene.pick(&stretched_ray).is_none());

        // Setting weight to 1.0 stretches +X face from x=0.5 to x=2.5 and renews the generation once.
        assert!(scene.set_morph_weights(mesh_id, &[1.0]));
        let stretched = scene.meshes()[0].morph_generation;
        assert_ne!(stretched, at_rest);
        assert!(scene.set_morph_weights(mesh_id, &[1.0]));
        assert_eq!(
            scene.meshes()[0].morph_generation,
            stretched,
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

    #[test]
    fn project_anchor_detects_opaque_occluders_ignores_glass_and_rejects_behind_camera() {
        let mut scene = Scene::new();
        let target_orb = scene.add_mesh(
            Mesh::new(SphereGeometry::new(0.6, 24), StandardMaterial::gold())
                .with_xyz(0.0, 0.0, 0.0),
        );
        let cam = PerspectiveCamera::new(0.7, 16.0 / 9.0, 0.1, 100.0)
            .look_at(Vec3::new(0.0, 0.0, 8.0), Vec3::ZERO)
            .into_camera();

        // 1. Unoccluded node anchor at orb center ignores self-sphere and projects to viewport center.
        let proj = scene
            .project_node_anchor(&cam, target_orb, Vec3::ZERO, 1280.0, 720.0)
            .expect("unoccluded anchor");
        assert!(!proj.occluded);
        assert!((proj.screen[0] - 640.0).abs() < 1e-3);
        assert!((proj.screen[1] - 360.0).abs() < 1e-3);
        assert!((proj.distance - 8.0).abs() < 1e-4);
        assert!((0.0..=1.0).contains(&proj.ndc_depth));

        // 2. Translucent and transmissive refractive glass panes placed in front do NOT occlude the anchor.
        let glass_pane = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.0, 3.0, 0.2),
                StandardMaterial::glass(0x88ccff, 0.35),
            )
            .with_xyz(0.0, 0.0, 3.0),
        );
        let refractive_pane = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.0, 3.0, 0.2),
                crate::material::PhysicalMaterial::refractive_glass(0xe0f2fe, 1.52, 0.04),
            )
            .with_xyz(0.0, 0.0, 2.5),
        );
        let through_glass = scene
            .project_node_anchor(&cam, target_orb, Vec3::ZERO, 1280.0, 720.0)
            .expect("anchor behind glass");
        assert!(
            !through_glass.occluded,
            "translucent and refractive glass must not mark UI anchor occluded"
        );
        let _ = (glass_pane, refractive_pane);

        // 3. Opaque wall placed between camera and orb flips occluded == true.
        let wall = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(3.0, 3.0, 0.4),
                StandardMaterial::obsidian(),
            )
            .with_xyz(0.0, 0.0, 4.0),
        );
        let blocked = scene
            .project_node_anchor(&cam, target_orb, Vec3::ZERO, 1280.0, 720.0)
            .expect("occluded anchor still projects screen coordinates");
        assert!(blocked.occluded);

        // Hiding the wall restores line-of-sight immediately.
        assert!(scene.set_visible(wall, false));
        let unblocked = scene
            .project_node_anchor(&cam, target_orb, Vec3::ZERO, 1280.0, 720.0)
            .expect("unblocked after hiding wall");
        assert!(!unblocked.occluded);

        // 4. Points behind the camera or beyond far clip plane return None.
        assert!(
            scene
                .project_anchor(&cam, Vec3::new(0.0, 0.0, 12.0), 1280.0, 720.0, None)
                .is_none()
        );
        assert!(
            scene
                .project_anchor(&cam, Vec3::new(0.0, 0.0, -150.0), 1280.0, 720.0, None)
                .is_none()
        );
    }

    #[test]
    fn scene_outlined_nodes_deduplicates_and_manages_selection_state() {
        let mut scene = Scene::new();
        let a = scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), StandardMaterial::gold()));
        let b = scene.add_mesh(Mesh::new(
            SphereGeometry::new(0.5, 16),
            StandardMaterial::chrome(),
        ));
        let c = scene.add_group("g", Transform::IDENTITY);

        assert!(scene.outlined_nodes().is_empty());
        assert!(!scene.is_outlined(a));

        scene.add_outlined_node(a);
        scene.add_outlined_node(b);
        scene.add_outlined_node(a);
        assert_eq!(scene.outlined_nodes(), &[a, b]);
        assert!(scene.is_outlined(a));
        assert!(scene.is_outlined(b));
        assert!(!scene.is_outlined(c));

        assert!(scene.remove_outlined_node(a));
        assert!(!scene.remove_outlined_node(a));
        assert_eq!(scene.outlined_nodes(), &[b]);

        scene.set_outlined_nodes([c, b, c, a]);
        assert_eq!(scene.outlined_nodes(), &[c, b, a]);

        scene.clear_outlined_nodes();
        assert!(scene.outlined_nodes().is_empty());
    }

    #[test]
    fn scene_environment_accepts_map_or_config_and_clears() {
        use crate::environment::EnvironmentMap;

        let map = EnvironmentMap::studio_softbox(16, 8);
        let id = map.content_id();
        let mut scene = Scene::new().with_environment(map);
        assert_eq!(
            scene.environment().map(|cfg| cfg.map.content_id()),
            Some(id)
        );
        assert_eq!(
            scene.environment().map(|cfg| cfg.background_blur),
            Some(0.0)
        );

        let blurred = EnvironmentConfig::new(EnvironmentMap::nebula_studio(16, 8))
            .with_background_blur(0.65)
            .with_intensity(1.25);
        scene.set_environment(Some(blurred));
        assert_eq!(
            scene.environment().map(|cfg| cfg.background_blur),
            Some(0.65)
        );

        scene.set_environment(None);
        assert!(scene.environment().is_none());
    }

    #[test]
    fn the_primitives_revision_moves_with_every_write_to_line_or_point_data_only() {
        let mut scene = Scene::new();
        let mut last = scene.primitives_revision();
        let mut moved = |scene: &Scene| {
            let now = scene.primitives_revision();
            std::mem::replace(&mut last, now) != now
        };
        let segment = [[Vec3::ZERO, Vec3::X]];
        let lines = scene.add_lines(LineSegments::new(&segment, [1.0; 4]));
        assert!(moved(&scene), "lines added");
        let cloud = scene.add_points(Points::new(vec![Vec3::Y], PointsMaterial::default()));
        assert!(moved(&scene), "points added");
        let _ = scene.lines();
        let _ = scene.points();
        scene.material_mut(lines);
        assert!(!moved(&scene), "reads and other edits leave it");
        if let Some(points) = scene.points_mut(cloud) {
            points.positions[0] = Vec3::Z;
        }
        assert!(moved(&scene), "points handed out");
        scene.lines_mut(lines);
        assert!(moved(&scene), "lines handed out");
        scene.remove_node(cloud);
        assert!(moved(&scene), "points removed");
        scene.upsert_lines("wire", LineSegments::new(&segment, [1.0; 4]));
        assert!(moved(&scene), "lines upserted");
        scene.clear_lines();
        assert!(moved(&scene), "lines cleared");
    }

    #[test]
    fn re_upserting_the_same_lines_or_points_is_not_a_primitive_edit() {
        let mut scene = Scene::new();
        let segment = [[Vec3::ZERO, Vec3::X]];
        let wire = || LineSegments::new(&segment, [1.0; 4]);
        let cloud = || Points::new(vec![Vec3::Y], PointsMaterial::default());
        scene.upsert_lines("wire", wire());
        scene.upsert_points("cloud", cloud());
        let settled = scene.primitives_revision();
        // A UI sync that restates the scene must not read as an edit.
        scene.upsert_lines("wire", wire());
        scene.upsert_points("cloud", cloud());
        assert_eq!(scene.primitives_revision(), settled, "identical re-upserts");
        scene.upsert_lines(
            "wire",
            LineSegments::new(&[[Vec3::ZERO, Vec3::Y]], [1.0; 4]),
        );
        let after_lines = scene.primitives_revision();
        assert_ne!(after_lines, settled, "different lines");
        scene.upsert_points(
            "cloud",
            Points::new(vec![Vec3::Z], PointsMaterial::default()),
        );
        assert_ne!(scene.primitives_revision(), after_lines, "different points");
    }

    #[test]
    fn studio_fill_intensity_and_node_wetness_configure_independently() {
        let mut scene = Scene::new()
            .with_environment_intensity(1.25)
            .with_studio_fill_intensity(0.0);
        assert!((scene.environment_intensity - 1.25).abs() < 1e-6);
        assert_eq!(scene.studio_fill_intensity, 0.0);

        scene.set_studio_fill_intensity(-2.0);
        assert_eq!(scene.studio_fill_intensity, 0.0);
        scene.set_studio_fill_intensity(f32::NAN);
        assert_eq!(scene.studio_fill_intensity, 1.0);

        scene
            .upsert_mesh("stone", BoxGeometry::cube(1.0), StandardMaterial::default())
            .set_wetness(0.75);
        let id = scene.node_id_of("stone").expect("stone node");
        let mat = scene.material_mut(id).expect("stone material");
        assert!((mat.wetness - 0.75).abs() < 1e-6);
    }

    #[test]
    fn has_transmissive_materials_tracks_additions_mutations_and_removals() {
        let mut scene = Scene::new();
        assert!(!scene.has_transmissive_materials());

        let opaque = scene.add_mesh(Mesh::new(
            BoxGeometry::cube(1.0),
            StandardMaterial::default(),
        ));
        assert!(!scene.has_transmissive_materials());

        let glass_mat = StandardMaterial {
            transmission: 0.9,
            ..StandardMaterial::default()
        };
        let glass = scene.add_mesh(Mesh::new(BoxGeometry::cube(1.0), glass_mat));
        assert!(scene.has_transmissive_materials());

        assert!(scene.remove_node(glass));
        assert!(!scene.has_transmissive_materials());

        scene
            .material_mut(opaque)
            .expect("opaque material")
            .transmission = 0.85;
        assert!(scene.has_transmissive_materials());

        scene.clear();
        assert!(!scene.has_transmissive_materials());
    }
}
