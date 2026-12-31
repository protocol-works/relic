//! Deterministic `.relicscene` scene prefab serialization ([`PrefabDocument`], [`PrefabNode`],
//! [`PrefabLight`], [`PrefabCamera`]) and Command-Pattern live scene undo/redo
//! ([`EditorHistory`], [`EditorCommand`]).
//!
//! A `.relicscene` document captures a hierarchical [`Scene`] assembly — groups, parametric 3D
//! primitives (`Box`, `Sphere`, `Cylinder`, `Capsule`, `Cone`, `Plane`, `Torus`), local
//! [`crate::Transform`]s, physically-based [`crate::StandardMaterial`] parameters,
//! directional/point/spot lights, background sRGB hex clear color, and an optional perspective
//! [`Camera`] — as clean, human-readable, deterministic JSON with zero external crate dependencies.
//!
//! ```
//! use relic_core::glam::Vec3;
//! use relic_core::{
//!     BoxGeometry, EditorCommand, EditorHistory, Mesh, PerspectiveCamera, PrefabDocument, Scene,
//!     SphereGeometry, StandardMaterial, Transform,
//! };
//!
//! let mut scene = Scene::new().with_background(0x0b0e14);
//! let group = scene.add_group("Pedestal", Transform::from_xyz(0.0, 0.4, 0.0));
//! let _plinth = scene.add_mesh_to(
//!     group,
//!     Mesh::new(BoxGeometry::new(1.4, 0.8, 1.4), StandardMaterial::obsidian())
//!         .with_name("Plinth"),
//! );
//! let orb = scene.add_mesh_to(
//!     group,
//!     Mesh::new(SphereGeometry::new(0.55, 32), StandardMaterial::gold())
//!         .with_name("Solar Orb")
//!         .with_xyz(0.0, 0.95, 0.0),
//! );
//!
//! let mut history = EditorHistory::new();
//! let before = scene.graph().node(orb).map(|n| n.transform).unwrap_or_default();
//! let after = before.with_xyz(0.0, 1.45, 0.0);
//! assert!(history.execute(&mut scene, EditorCommand::set_transform(orb, before, after)));
//! assert!(history.undo(&mut scene));
//! assert!(history.redo(&mut scene));
//!
//! let cam = PerspectiveCamera::new(0.6, 16.0 / 9.0, 0.1, 100.0)
//!     .look_at(Vec3::new(0.0, 2.2, 6.5), Vec3::new(0.0, 0.9, 0.0));
//! let json = PrefabDocument::from_scene_with_camera(&scene, &cam)
//!     .with_name("Solar Pedestal")
//!     .to_json_string();
//!
//! let parsed = PrefabDocument::from_json_str(&json).expect("valid .relicscene");
//! let mut loaded = Scene::new();
//! let instance = parsed.instantiate_into(&mut loaded);
//! assert_eq!(instance.node_ids.len(), 3);
//! assert!(instance.camera.is_some());
//! ```

mod format;
mod history;
mod json_lex;
#[cfg(test)]
mod tests;
mod types;
mod validate;

use std::fmt;
use std::path::Path;

use crate::camera::Camera;
use crate::color::{hex_rgb, linear_to_srgb, srgb_to_linear};
use crate::scene::NodeId;
use crate::world::{Mesh, Scene};

pub use history::{
    DEFAULT_EDITOR_HISTORY_LIMIT, EditorCommand, EditorHistory, NodeSubtreeSnapshot, SavedNodeEntry,
};
pub use types::{
    PrefabCamera, PrefabLight, PrefabMaterial, PrefabMesh, PrefabNode, PrefabPrimitive,
};

/// Current `.relicscene` JSON prefab format version (`1`).
pub const PREFAB_FORMAT_VERSION: u32 = 1;

/// Maximum permitted parent-to-child hierarchy depth in a `.relicscene` document (`64`).
pub const MAX_PREFAB_DEPTH: usize = 64;

const INTERNAL_NODE_PREFIX: &str = "__relic_";

/// Errors returned while parsing, validating, reading, or writing a `.relicscene` prefab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefabError {
    /// Input was not valid UTF-8 or RFC-8259 JSON at byte `offset`.
    MalformedJson {
        /// Zero-based byte offset where JSON lexing or syntax failed.
        offset: usize,
        /// Human-readable syntax diagnostic.
        reason: String,
    },
    /// Document declared a format `version` other than [`PREFAB_FORMAT_VERSION`].
    UnsupportedVersion(u32),
    /// A required JSON object property was missing.
    MissingField(&'static str),
    /// A field carried an unexpected JSON type, unknown variant name, or out-of-range value.
    InvalidField {
        /// Dotted or indexed field path (for example `"nodes[2].mesh.primitive"`).
        field: String,
        /// Explanation of why the value was rejected.
        reason: String,
    },
    /// Node parent index was out of bounds, cyclic, or nested deeper than [`MAX_PREFAB_DEPTH`].
    InvalidHierarchy(String),
    /// Filesystem I/O failure when loading or saving a `.relicscene` file.
    Io(String),
}

impl fmt::Display for PrefabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedJson { offset, reason } => {
                write!(f, "malformed .relicscene JSON at byte {offset}: {reason}")
            }
            Self::UnsupportedVersion(v) => write!(
                f,
                "unsupported .relicscene version {v} (expected {PREFAB_FORMAT_VERSION})"
            ),
            Self::MissingField(field) => {
                write!(f, "missing required .relicscene field '{field}'")
            }
            Self::InvalidField { field, reason } => {
                write!(f, "invalid .relicscene field '{field}': {reason}")
            }
            Self::InvalidHierarchy(reason) => {
                write!(f, "invalid .relicscene node hierarchy: {reason}")
            }
            Self::Io(reason) => write!(f, ".relicscene I/O error: {reason}"),
        }
    }
}

impl std::error::Error for PrefabError {}

/// Handle mapping returned by [`PrefabDocument::instantiate_into`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrefabInstance {
    /// Root [`NodeId`]s spawned directly at the top level of the target [`Scene`].
    pub root_nodes: Vec<NodeId>,
    /// Spawned [`NodeId`] corresponding to each entry in [`PrefabDocument::nodes`].
    pub node_ids: Vec<NodeId>,
    /// Optional reconstructed perspective [`Camera`].
    pub camera: Option<Camera>,
}

/// Deterministic `.relicscene` prefab document containing nodes, PBR materials, lights, and an
/// optional perspective camera.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabDocument {
    /// Format schema version ([`PREFAB_FORMAT_VERSION`]).
    pub version: u32,
    /// Human-readable prefab or scene title.
    pub name: String,
    /// Background clear color as `0xRRGGBB` sRGB hex.
    pub background_hex: u32,
    /// Hierarchical node table (groups and parametric meshes).
    pub nodes: Vec<PrefabNode>,
    /// Scene lights (directional, point, and spot).
    pub lights: Vec<PrefabLight>,
    /// Optional saved perspective camera pose and projection.
    pub camera: Option<PrefabCamera>,
}

impl Default for PrefabDocument {
    fn default() -> Self {
        Self::new("Relic Scene")
    }
}

#[inline]
pub(crate) fn linear_rgb_to_hex(linear: [f32; 3]) -> u32 {
    let clean = [
        if linear[0].is_finite() {
            linear[0].max(0.0)
        } else {
            0.0
        },
        if linear[1].is_finite() {
            linear[1].max(0.0)
        } else {
            0.0
        },
        if linear[2].is_finite() {
            linear[2].max(0.0)
        } else {
            0.0
        },
    ];
    let srgb = linear_to_srgb(clean);
    let r = (srgb[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (srgb[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (srgb[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

impl PrefabDocument {
    /// Creates an empty v1 [`PrefabDocument`] named `name` with dark studio background `0x07080b`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            version: PREFAB_FORMAT_VERSION,
            name: name.into(),
            background_hex: 0x07080b,
            nodes: Vec::new(),
            lights: Vec::new(),
            camera: None,
        }
    }

    /// Builder replacing [`Self::name`].
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Builder replacing [`Self::background_hex`] (`0xRRGGBB` sRGB).
    #[must_use]
    pub const fn with_background_hex(mut self, background_hex: u32) -> Self {
        self.background_hex = background_hex & 0xff_ffff;
        self
    }

    /// Builder setting [`Self::camera`].
    #[must_use]
    pub const fn with_camera(mut self, camera: PrefabCamera) -> Self {
        self.camera = Some(camera);
        self
    }

    /// Builder appending a [`PrefabNode`].
    #[must_use]
    pub fn with_node(mut self, node: PrefabNode) -> Self {
        self.nodes.push(node);
        self
    }

    /// Builder appending a [`PrefabLight`].
    #[must_use]
    pub fn with_light(mut self, light: PrefabLight) -> Self {
        self.lights.push(light);
        self
    }

    /// Captures all hierarchical groups, parametric meshes, PBR materials, background clear color,
    /// and directional/point/spot lights from `scene`.
    ///
    /// Internal editor gizmo/helper subtrees prefixed with `"__relic_"` (such as
    /// [`crate::TransformControls`]) and non-mesh debug line/point/sprite leaves are automatically
    /// omitted so live viewports export clean scene prefabs.
    pub fn from_scene(scene: &Scene) -> Self {
        let graph = scene.graph();
        let mut slot_to_prefab: Vec<Option<usize>> = vec![None; graph.slot_capacity()];
        let mut skipped_slots: Vec<bool> = vec![false; graph.slot_capacity()];
        let mut nodes = Vec::new();

        for (id, snode) in graph.iter() {
            let slot = id.index();
            let parent_skipped = snode
                .parent
                .and_then(|p| skipped_slots.get(p.index()).copied())
                .unwrap_or(false);
            if parent_skipped || snode.name.starts_with(INTERNAL_NODE_PREFIX) {
                if let Some(flag) = skipped_slots.get_mut(slot) {
                    *flag = true;
                }
                continue;
            }

            let prefab_mesh = if let Some(entry) = scene.mesh(id) {
                PrefabPrimitive::from_geometry(&entry.geometry).map(|primitive| PrefabMesh {
                    primitive,
                    material: PrefabMaterial::from_standard(entry.material),
                    cast_shadow: entry.cast_shadow,
                    receive_shadow: entry.receive_shadow,
                    pickable: entry.pickable,
                })
            } else if scene.is_pure_group(id) {
                None
            } else {
                if graph.children(id).next().is_none() {
                    if let Some(flag) = skipped_slots.get_mut(slot) {
                        *flag = true;
                    }
                    continue;
                }
                None
            };

            let parent = snode
                .parent
                .and_then(|p| slot_to_prefab.get(p.index()).copied().flatten());
            let prefab_idx = nodes.len();
            if let Some(slot_entry) = slot_to_prefab.get_mut(slot) {
                *slot_entry = Some(prefab_idx);
            }
            nodes.push(PrefabNode {
                name: snode.name.clone(),
                parent,
                transform: snode.transform,
                mesh: prefab_mesh,
            });
        }

        let mut lights = Vec::with_capacity(
            1 + scene.extra_directional_lights().len()
                + scene.point_lights().len()
                + scene.spot_lights().len(),
        );
        lights.push(PrefabLight::from_directional(&scene.directional_light));
        for dir in scene.extra_directional_lights() {
            lights.push(PrefabLight::from_directional(dir));
        }
        for pt in scene.point_lights() {
            lights.push(PrefabLight::from_point(pt));
        }
        for sp in scene.spot_lights() {
            lights.push(PrefabLight::from_spot(sp));
        }

        Self {
            version: PREFAB_FORMAT_VERSION,
            name: String::from("Relic Scene"),
            background_hex: linear_rgb_to_hex(scene.background),
            nodes,
            lights,
            camera: None,
        }
    }

    /// Like [`Self::from_scene`], additionally recording `camera` when it uses a perspective
    /// projection.
    pub fn from_scene_with_camera(scene: &Scene, camera: &Camera) -> Self {
        let mut doc = Self::from_scene(scene);
        doc.camera = PrefabCamera::from_camera(camera);
        doc
    }

    /// Validates format version, numeric invariants, cycle freedom, and [`MAX_PREFAB_DEPTH`],
    /// returning a topological node instantiation order (`parent` always precedes `child`).
    pub fn validate(&self) -> Result<Vec<usize>, PrefabError> {
        validate::validate_document(self)
    }

    /// Spawns this prefab's background color, directional/point/spot lights, and full hierarchical
    /// node graph into `scene`, returning the spawned [`PrefabInstance`] handle map.
    pub fn instantiate_into(&self, scene: &mut Scene) -> PrefabInstance {
        scene.background = srgb_to_linear(hex_rgb(self.background_hex & 0xff_ffff));

        let mut applied_primary_dir = false;
        for &light in &self.lights {
            match light {
                PrefabLight::Directional { .. } => {
                    if let Some(dir) = light.to_directional() {
                        if !applied_primary_dir {
                            scene.directional_light = dir;
                            applied_primary_dir = true;
                        } else {
                            scene.add_directional_light(dir);
                        }
                    }
                }
                PrefabLight::Point { .. } => {
                    if let Some(pt) = light.to_point() {
                        scene.add_point_light(pt);
                    }
                }
                PrefabLight::Spot { .. } => {
                    if let Some(sp) = light.to_spot() {
                        scene.add_spot_light(sp);
                    }
                }
            }
        }

        let order = self
            .validate()
            .unwrap_or_else(|_| (0..self.nodes.len()).collect());
        let mut spawned: Vec<Option<NodeId>> = vec![None; self.nodes.len()];
        let mut root_nodes = Vec::new();

        for idx in order {
            let Some(pnode) = self.nodes.get(idx) else {
                continue;
            };
            let parent_id = pnode.parent.and_then(|p| spawned.get(p).copied().flatten());
            let node_id = match pnode.mesh {
                Some(pmesh) => {
                    let mesh =
                        Mesh::new(pmesh.primitive.to_geometry(), pmesh.material.to_standard())
                            .with_name(pnode.name.clone())
                            .with_transform(pnode.transform)
                            .with_cast_shadow(pmesh.cast_shadow)
                            .with_receive_shadow(pmesh.receive_shadow)
                            .with_pickable(pmesh.pickable);
                    match parent_id {
                        Some(parent) => scene.add_mesh_to(parent, mesh),
                        None => scene.add_mesh(mesh),
                    }
                }
                None => match parent_id {
                    Some(parent) => scene.add_group_to(parent, pnode.name.clone(), pnode.transform),
                    None => scene.add_group(pnode.name.clone(), pnode.transform),
                },
            };
            if parent_id.is_none() {
                root_nodes.push(node_id);
            }
            if let Some(slot) = spawned.get_mut(idx) {
                *slot = Some(node_id);
            }
        }

        let node_ids = spawned.into_iter().flatten().collect();
        PrefabInstance {
            root_nodes,
            node_ids,
            camera: self.camera.map(PrefabCamera::to_camera),
        }
    }

    /// Serializes this document to a human-readable, deterministic `.relicscene` JSON string.
    pub fn to_json_string(&self) -> String {
        format::serialize_document(self)
    }

    /// Serializes this document to UTF-8 `.relicscene` JSON bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_json_string().into_bytes()
    }

    /// Parses and validates a `.relicscene` JSON string.
    pub fn from_json_str(src: &str) -> Result<Self, PrefabError> {
        format::parse_document(src)
    }

    /// Parses and validates UTF-8 `.relicscene` JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PrefabError> {
        let src = std::str::from_utf8(bytes).map_err(|err| PrefabError::MalformedJson {
            offset: err.valid_up_to(),
            reason: String::from("input is not valid UTF-8"),
        })?;
        Self::from_json_str(src)
    }

    /// Reads, parses, and validates a `.relicscene` file from disk.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, PrefabError> {
        let bytes = std::fs::read(path.as_ref()).map_err(|err| PrefabError::Io(err.to_string()))?;
        Self::from_bytes(&bytes)
    }

    /// Writes this `.relicscene` document to `path` on disk.
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), PrefabError> {
        std::fs::write(path.as_ref(), self.to_bytes())
            .map_err(|err| PrefabError::Io(err.to_string()))
    }
}
