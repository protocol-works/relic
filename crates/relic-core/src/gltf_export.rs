//! [`Scene`] → glTF 2.0 export (`THREE.GLTFExporter` analogue).
//!
//! [`write_glb`] serializes a whole [`Scene`] into a self-contained binary `.glb`;
//! [`GltfExporter`] adds subtree selection, [`AnimationClip`] export, and texture encoding
//! options. The output loads back through [`crate::parse_glb`]; with the default PNG textures it
//! is standard glTF 2.0 for other tools to read.
//!
//! ```
//! use relic_core::{
//!     BoxGeometry, GltfExporter, Mesh, Scene, StandardMaterial, Transform, parse_glb, write_glb,
//! };
//!
//! let mut scene = Scene::new();
//! let rig = scene.add_group("rig", Transform::from_xyz(0.0, 1.0, 0.0));
//! scene.add_mesh_to(
//!     rig,
//!     Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::gold()).with_name("crate"),
//! );
//!
//! let asset = parse_glb(&write_glb(&scene)).expect("exported .glb parses");
//! assert_eq!(asset.nodes[1].name, "crate");
//! assert_eq!(asset.meshes[0].primitives[0].mesh.indices.len(), 36);
//!
//! // Export only the `rig` subtree as base64-embedded `.gltf` JSON.
//! let json = GltfExporter::new().with_root(rig).write_gltf(&scene);
//! assert!(json.starts_with('{'));
//! ```
//!
//! # What is exported
//!
//! * The node hierarchy with names and local TRS transforms.
//! * [`crate::Mesh`] geometry (procedural [`Geometry`] is tessellated) with its lightmap UVs
//!   as `TEXCOORD_1`, [`MorphTarget`]s and weights, [`crate::SkinnedMesh`]es with their [`Skeleton`] as a glTF skin, and the
//!   highest-detail level of each [`crate::Lod`].
//! * [`StandardMaterial`]s as metallic-roughness PBR plus `KHR_materials_clearcoat`,
//!   `_transmission`, `_volume`, `_ior`, `_sheen`, `_anisotropy`, `_iridescence`, and
//!   `_emissive_strength`, with every referenced
//!   [`crate::Texture2D`] embedded as PNG.
//! * [`AnimationClip`] translation, rotation, scale, and morph-weight tracks.
//!
//! A material, skeleton, or unmorphed geometry that several nodes use is written once and shared,
//! and so is a texture referenced through the same [`TextureId`].
//!
//! # Input glTF cannot hold
//!
//! The file stays valid when the scene holds values glTF forbids:
//!
//! * Rotations of nodes and rotation keyframes are normalized; a zero rotation becomes the
//!   identity.
//! * Material values glTF limits to `0..=1` are clamped (see
//!   [`ImportedMaterial::from_standard_material`]).
//! * Triangles that index past their mesh's vertices are left out, as are one or two indices
//!   after the last whole triangle.
//! * An animation track is skipped unless its key times are finite, not negative, and strictly
//!   increasing, and so is a second track for a property of a node the clip already animates.
//! * A skeleton that lists a bone twice, or a removed node, exports its mesh in bind pose
//!   without a skin.
//! * A skeleton whose bones share no parent gets one: every top-level node of the export moves
//!   under an added identity node named `skeleton_root`.
//!
//! # What has no glTF equivalent
//!
//! * `uv_scale` / `uv_offset` are baked into the exported texture coordinates.
//! * A roughness map is written as `metallicRoughnessTexture`; Relic reads only its green channel,
//!   other viewers also read blue as metalness.
//! * [`crate::ShaderMaterial`] meshes export their fallback [`StandardMaterial`]; `rim`,
//!   `wireframe`, and additive blending (written as `BLEND`) are dropped.
//! * Sprites, lines, points, ribbons, VAT meshes, lights, fog, and the environment are skipped,
//!   as are material opacity / emissive animation tracks.

use crate::animation::{AnimationClip, Interpolation, KeyframeTrack, TrackTarget, TrackValues};
use crate::assets::{
    GlbBuilder, ImportedAnimation, ImportedAnimationChannel, ImportedChannelProperty,
    ImportedInterpolation, ImportedMaterial, ImportedMesh, ImportedMorphTarget, ImportedNode,
    ImportedPrimitive, ImportedSkin,
};
use crate::geometry::{Geometry, MeshData};
use crate::material::StandardMaterial;
use crate::png::encode_png;
use crate::scene::NodeId;
use crate::skin::{MorphTarget, Skeleton, SkinnedMeshEntry};
use crate::texture::TextureId;
use crate::world::Scene;
use glam::Quat;

#[cfg(test)]
mod tests;

/// Encoding used for textures embedded by [`GltfExporter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GltfImageFormat {
    /// Lossless `image/png` readable by every glTF 2.0 viewer (default).
    #[default]
    Png,
    /// Uncompressed `image/x-rgba8` understood only by Relic's own loader; skips PNG compression
    /// for in-memory round trips.
    RawRgba8,
}

/// Serializes a whole [`Scene`] into a binary glTF 2.0 `.glb` buffer with default
/// [`GltfExporter`] settings (visible nodes only, PNG textures, no animations).
pub fn write_glb(scene: &Scene) -> Vec<u8> {
    GltfExporter::new().write_glb(scene)
}

/// Configurable [`Scene`] → glTF 2.0 exporter; see the [module docs](self) for the exact mapping.
#[derive(Clone, Debug)]
pub struct GltfExporter<'a> {
    roots: Vec<NodeId>,
    clips: Vec<&'a AnimationClip>,
    only_visible: bool,
    image_format: GltfImageFormat,
}

impl Default for GltfExporter<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> GltfExporter<'a> {
    /// Creates an exporter covering the whole scene: visible nodes only, PNG textures, no clips.
    pub const fn new() -> Self {
        Self {
            roots: Vec::new(),
            clips: Vec::new(),
            only_visible: true,
            image_format: GltfImageFormat::Png,
        }
    }

    /// Restricts the export to the subtree under `root` (repeatable for several subtrees).
    ///
    /// Each selected root becomes a glTF scene root keeping its *local* transform. Skeleton joints
    /// living outside the selection are still exported, together with their ancestors, so skinned
    /// meshes stay intact; those nodes come without their own meshes. A selected root below such
    /// an ancestor stays its descendant in the file instead of becoming a scene root.
    #[must_use]
    pub fn with_root(mut self, root: NodeId) -> Self {
        self.roots.push(root);
        self
    }

    /// Restricts the export to the subtrees under `roots`; see [`Self::with_root`].
    #[must_use]
    pub fn with_roots(mut self, roots: impl IntoIterator<Item = NodeId>) -> Self {
        self.roots.extend(roots);
        self
    }

    /// Adds an animation `clip` whose tracks target nodes of the exported scene.
    ///
    /// Tracks aimed at nodes outside the export, material tracks, and tracks whose value layout
    /// does not match their target are skipped; a clip left without tracks is omitted.
    #[must_use]
    pub fn with_clip(mut self, clip: &'a AnimationClip) -> Self {
        self.clips.push(clip);
        self
    }

    /// Adds several animation clips (e.g. [`crate::AnimationMixer::clips`]); see [`Self::with_clip`].
    #[must_use]
    pub fn with_clips(mut self, clips: impl IntoIterator<Item = &'a AnimationClip>) -> Self {
        self.clips.extend(clips);
        self
    }

    /// When `true` (default), nodes with `visible = false` are left out along with their
    /// subtrees, since glTF has no visibility flag; `false` exports them as ordinary nodes.
    ///
    /// A hidden node that an exported skinned mesh uses as a joint is still written, as an empty
    /// node without its meshes, along with its ancestors.
    #[must_use]
    pub const fn with_only_visible(mut self, only_visible: bool) -> Self {
        self.only_visible = only_visible;
        self
    }

    /// Selects the embedded texture encoding (default [`GltfImageFormat::Png`]).
    #[must_use]
    pub const fn with_image_format(mut self, image_format: GltfImageFormat) -> Self {
        self.image_format = image_format;
        self
    }

    /// Serializes `scene` into a binary glTF 2.0 `.glb` buffer.
    pub fn write_glb(&self, scene: &Scene) -> Vec<u8> {
        self.to_builder(scene).build()
    }

    /// Serializes `scene` into standalone `.gltf` JSON with the binary buffer embedded as a
    /// base64 `data:` URI.
    pub fn write_gltf(&self, scene: &Scene) -> String {
        self.to_builder(scene).build_gltf_embedded()
    }

    /// Converts `scene` into a [`GlbBuilder`], for callers that want to append further nodes,
    /// meshes, or animations before serializing.
    pub fn to_builder(&self, scene: &Scene) -> GlbBuilder {
        let nodes = NodeSet::collect(scene, &self.roots, self.only_visible);
        let mut state = ExportState {
            scene,
            image_format: self.image_format,
            builder: GlbBuilder::new(),
            textures: Vec::new(),
            materials: Vec::new(),
            static_meshes: Vec::new(),
            skins: Vec::new(),
            attachments: vec![None; nodes.order.len()],
            extra_nodes: Vec::new(),
            nodes,
        };
        state.attach_renderables();
        state.emit_nodes();
        for clip in &self.clips {
            state.emit_clip(clip);
        }
        state.builder
    }
}

/// The exported subset of a scene graph: glTF node order plus the reverse arena-slot lookup.
struct NodeSet {
    order: Vec<NodeId>,
    index: Vec<Option<usize>>,
    /// How many leading nodes of `order` the selection walk reached. Later ones are joints, and
    /// ancestors of joints, exported only to keep skins intact: they carry no renderables.
    selected: usize,
}

impl NodeSet {
    fn get(&self, id: NodeId) -> Option<usize> {
        self.index.get(id.index()).copied().flatten()
    }

    /// Like [`Self::get`], but only for nodes the selection itself covers.
    fn get_selected(&self, id: NodeId) -> Option<usize> {
        self.get(id).filter(|&index| index < self.selected)
    }

    fn insert(&mut self, id: NodeId) {
        if let Some(slot) = self.index.get_mut(id.index())
            && slot.is_none()
        {
            *slot = Some(self.order.len());
            self.order.push(id);
        }
    }

    /// Walks the selected subtrees depth-first (parents before children, siblings in scene order),
    /// then pulls in skeleton joints that the walk did not reach.
    fn collect(scene: &Scene, requested: &[NodeId], only_visible: bool) -> Self {
        let graph = scene.graph();
        let slot_count = graph.iter().last().map_or(0, |(id, _)| id.index() + 1);
        let mut children: Vec<Vec<NodeId>> = vec![Vec::new(); slot_count];
        let mut top_level = Vec::new();
        for (id, node) in graph.iter() {
            match node.parent.and_then(|p| children.get_mut(p.index())) {
                Some(siblings) => siblings.push(id),
                None => top_level.push(id),
            }
        }

        // A requested root nested under another requested root is already covered by it.
        let nested = |root: NodeId| {
            let mut ancestor = graph.node(root).and_then(|n| n.parent);
            while let Some(id) = ancestor {
                if requested.contains(&id) {
                    return true;
                }
                ancestor = graph.node(id).and_then(|n| n.parent);
            }
            false
        };
        let roots: Vec<NodeId> = if requested.is_empty() {
            top_level
        } else {
            requested
                .iter()
                .copied()
                .filter(|&root| graph.node(root).is_some() && !nested(root))
                .collect()
        };

        let mut set = Self {
            order: Vec::new(),
            index: vec![None; slot_count],
            selected: 0,
        };
        let mut stack: Vec<NodeId> = roots.into_iter().rev().collect();
        while let Some(id) = stack.pop() {
            let visible = graph.node(id).is_some_and(|n| n.transform.visible);
            if (only_visible && !visible) || set.get(id).is_some() {
                continue;
            }
            set.insert(id);
            stack.extend(children[id.index()].iter().rev());
        }

        set.selected = set.order.len();
        for entry in scene.skinned_meshes() {
            if set.get_selected(entry.node).is_none() {
                continue;
            }
            for &joint in &entry.skeleton.joints {
                let mut chain = Vec::new();
                let mut cursor = Some(joint);
                while let Some(id) = cursor
                    && set.get(id).is_none()
                {
                    let Some(node) = graph.node(id) else {
                        chain.clear();
                        break;
                    };
                    chain.push(id);
                    cursor = node.parent;
                }
                for &id in chain.iter().rev() {
                    set.insert(id);
                }
            }
        }
        set
    }
}

/// glTF mesh (and optional skin) bound to an exported node, plus its morph target count.
#[derive(Clone, Copy)]
struct Attachment {
    mesh: usize,
    skin: Option<usize>,
    morph_targets: usize,
}

/// Dedupe record for unmorphed, unskinned geometry.
struct StaticMesh {
    geometry: Geometry,
    /// Bit patterns of the baked `[scale_u, scale_v, offset_u, offset_v]` UV transform.
    uv_transform: [u32; 4],
    material: usize,
    mesh: usize,
}

struct ExportState<'s> {
    scene: &'s Scene,
    image_format: GltfImageFormat,
    builder: GlbBuilder,
    nodes: NodeSet,
    /// Exported glTF texture index per scene [`TextureId`].
    textures: Vec<(TextureId, usize)>,
    /// Exported materials (UV transform normalized away); position = glTF material index.
    materials: Vec<StandardMaterial>,
    static_meshes: Vec<StaticMesh>,
    skins: Vec<(Skeleton, usize)>,
    /// Renderable bound to each exported node, indexed like [`NodeSet::order`].
    attachments: Vec<Option<Attachment>>,
    /// Further renderables sharing an already-occupied node: `(parent glTF node, attachment)`.
    extra_nodes: Vec<(usize, Attachment)>,
}

fn uv_transform(material: &StandardMaterial) -> [f32; 4] {
    let ([su, sv], [ou, ov]) = (material.uv_scale, material.uv_offset);
    [su, sv, ou, ov]
}

/// Bakes a material UV transform into `mesh`'s texture coordinates; `None` for empty geometry.
///
/// Only whole triangles whose indices all name a vertex are kept, since glTF allows no others.
fn baked_mesh(mut mesh: MeshData, [su, sv, ou, ov]: [f32; 4]) -> Option<MeshData> {
    let in_range = |triangle: &[u16; 3]| {
        triangle
            .iter()
            .all(|&i| usize::from(i) < mesh.vertices.len())
    };
    let (triangles, rest) = mesh.indices.as_chunks::<3>();
    if !rest.is_empty() || !triangles.iter().all(in_range) {
        mesh.indices = triangles
            .iter()
            .filter(|t| in_range(t))
            .flatten()
            .copied()
            .collect();
    }
    if mesh.indices.is_empty() {
        return None;
    }
    if [su, sv, ou, ov].map(f32::to_bits) != [1.0f32, 1.0, 0.0, 0.0].map(f32::to_bits) {
        for vertex in &mut mesh.vertices {
            vertex.uv = [vertex.uv[0] * su + ou, vertex.uv[1] * sv + ov];
        }
    }
    Some(mesh)
}

/// Converts morph targets, padding or truncating deltas to the `vertex_count` glTF requires.
fn export_morph_targets(targets: &[MorphTarget], vertex_count: usize) -> Vec<ImportedMorphTarget> {
    targets
        .iter()
        .map(|target| {
            let mut positions = target.position_deltas.clone();
            positions.resize(vertex_count, [0.0; 3]);
            let mut normals = target.normal_deltas.clone();
            if !normals.is_empty() {
                normals.resize(vertex_count, [0.0; 3]);
            }
            ImportedMorphTarget::new(target.name.clone(), positions).with_normal_deltas(normals)
        })
        .collect()
}

/// The unit quaternion glTF requires for `rotation`; the identity when it has no direction.
fn unit_rotation(rotation: Quat) -> Quat {
    let length = rotation.length();
    if (length - 1.0).abs() <= 1e-6 {
        // Already unit: dividing would only move the last bit and break exact round trips.
        rotation
    } else if length.is_finite() && length > 0.0 {
        rotation / length
    } else {
        Quat::IDENTITY
    }
}

fn padded_weights(weights: &[f32], count: usize) -> Vec<f32> {
    let mut weights = weights.to_vec();
    weights.resize(count, 0.0);
    weights
}

impl ExportState<'_> {
    fn texture_index(&mut self, id: Option<TextureId>) -> Option<usize> {
        let id = id?;
        if let Some(&(_, index)) = self.textures.iter().find(|(known, _)| *known == id) {
            return Some(index);
        }
        let texture = self.scene.texture(id)?;
        let index = match self.image_format {
            GltfImageFormat::Png => self.builder.add_raw_texture(
                format!("texture_{}", self.textures.len()),
                "image/png",
                encode_png(texture),
                texture.wrap(),
                texture.filter(),
            ),
            GltfImageFormat::RawRgba8 => self.builder.add_texture(texture),
        };
        self.textures.push((id, index));
        Some(index)
    }

    fn material_index(&mut self, material: &StandardMaterial) -> usize {
        let mut key = *material;
        key.uv_scale = [1.0, 1.0];
        key.uv_offset = [0.0, 0.0];
        if let Some(index) = self.materials.iter().position(|known| *known == key) {
            return index;
        }
        let name = format!("material_{}", self.materials.len());
        let mut imported = ImportedMaterial::from_standard_material(name, &key);
        imported.base_color_texture = self.texture_index(key.albedo_map);
        imported.metallic_roughness_texture = self.texture_index(key.roughness_map);
        imported.normal_texture = self.texture_index(key.normal_map);
        imported.occlusion_texture = self.texture_index(key.ao_map);
        imported.emissive_texture = self.texture_index(key.emissive_map);
        self.materials.push(key);
        self.builder.add_material(imported)
    }

    fn static_mesh(
        &mut self,
        name: &str,
        geometry: &Geometry,
        material: &StandardMaterial,
        morph_targets: &[MorphTarget],
        morph_weights: &[f32],
    ) -> Option<Attachment> {
        let uv_transform = uv_transform(material);
        let material = self.material_index(material);
        let shareable = morph_targets.is_empty();
        if shareable
            && let Some(known) = self.static_meshes.iter().find(|known| {
                known.material == material
                    && known.uv_transform == uv_transform.map(f32::to_bits)
                    && known.geometry == *geometry
            })
        {
            return Some(Attachment {
                mesh: known.mesh,
                skin: None,
                morph_targets: 0,
            });
        }
        let mesh = baked_mesh(geometry.to_mesh_data(), uv_transform)?;
        let targets = export_morph_targets(morph_targets, mesh.vertices.len());
        let attachment = Attachment {
            mesh: self.builder.add_imported_mesh(ImportedMesh {
                name: name.to_owned(),
                weights: padded_weights(morph_weights, targets.len()),
                primitives: vec![ImportedPrimitive {
                    mesh,
                    material: Some(material),
                    skin_joints: Vec::new(),
                    skin_weights: Vec::new(),
                    morph_targets: targets,
                }],
            }),
            skin: None,
            morph_targets: morph_targets.len(),
        };
        if shareable {
            self.static_meshes.push(StaticMesh {
                geometry: geometry.clone(),
                uv_transform: uv_transform.map(f32::to_bits),
                material,
                mesh: attachment.mesh,
            });
        }
        Some(attachment)
    }

    /// Exports `skeleton` as a glTF skin, or `None` when it is empty, references removed nodes, or
    /// lists a joint twice, which glTF forbids (the mesh then falls back to its static bind pose).
    fn skin_index(&mut self, name: &str, skeleton: &Skeleton) -> Option<usize> {
        if let Some((_, index)) = self.skins.iter().find(|(known, _)| known == skeleton) {
            return Some(*index);
        }
        let joints: Vec<usize> = skeleton
            .joints
            .iter()
            .map(|&joint| self.nodes.get(joint))
            .collect::<Option<_>>()?;
        let repeated = |(slot, joint): (usize, &usize)| joints[..slot].contains(joint);
        if joints.is_empty() || joints.iter().enumerate().any(repeated) {
            return None;
        }
        let index = self.builder.add_skin(ImportedSkin::new(
            name,
            joints,
            skeleton.inverse_bind_matrices.clone(),
        ));
        self.skins.push((skeleton.clone(), index));
        Some(index)
    }

    fn skinned_mesh(&mut self, name: &str, entry: &SkinnedMeshEntry) -> Option<Attachment> {
        let mesh = baked_mesh((*entry.base_mesh).clone(), uv_transform(&entry.material))?;
        let vertex_count = mesh.vertices.len();
        let material = self.material_index(&entry.material);
        let skin = self.skin_index(name, &entry.skeleton);
        let joint_count = entry.skeleton.joints.len();
        let (mut skin_joints, mut skin_weights) = (Vec::new(), Vec::new());
        if skin.is_some() {
            // Out-of-range joint slots would make the file invalid; fold them onto joint 0.
            skin_joints = entry
                .joints
                .iter()
                .map(|slots| slots.map(|j| if usize::from(j) < joint_count { j } else { 0 }))
                .collect();
            skin_joints.resize(vertex_count, [0; 4]);
            skin_weights = entry.weights.to_vec();
            skin_weights.resize(vertex_count, [1.0, 0.0, 0.0, 0.0]);
        }
        let targets = export_morph_targets(&entry.morph_targets, vertex_count);
        Some(Attachment {
            morph_targets: targets.len(),
            skin,
            mesh: self.builder.add_imported_mesh(ImportedMesh {
                name: name.to_owned(),
                weights: padded_weights(&entry.morph_weights, targets.len()),
                primitives: vec![ImportedPrimitive {
                    mesh,
                    material: Some(material),
                    skin_joints,
                    skin_weights,
                    morph_targets: targets,
                }],
            }),
        })
    }

    fn node_name(&self, id: NodeId) -> &str {
        self.scene.graph().node(id).map_or("", |n| n.name.as_str())
    }

    /// Binds `attachment` to `node`, or queues a leaf child when the node already renders something.
    fn attach(&mut self, node: usize, attachment: Option<Attachment>) {
        let Some(attachment) = attachment else {
            return;
        };
        match &mut self.attachments[node] {
            Some(_) => self.extra_nodes.push((node, attachment)),
            slot => *slot = Some(attachment),
        }
    }

    fn attach_renderables(&mut self) {
        let scene = self.scene;
        for entry in scene.meshes() {
            if let Some(node) = self.nodes.get_selected(entry.node) {
                let name = self.node_name(entry.node).to_owned();
                let attachment = self.static_mesh(
                    &name,
                    &entry.geometry,
                    &entry.material,
                    &entry.morph_targets,
                    &entry.morph_weights,
                );
                self.attach(node, attachment);
            }
        }
        for entry in scene.skinned_meshes() {
            if let Some(node) = self.nodes.get_selected(entry.node) {
                let name = self.node_name(entry.node).to_owned();
                let attachment = self.skinned_mesh(&name, entry);
                self.attach(node, attachment);
            }
        }
        for entry in scene.lods() {
            if let Some(node) = self.nodes.get_selected(entry.node)
                && let Some(finest) = entry.levels.first()
            {
                let name = self.node_name(entry.node).to_owned();
                let attachment =
                    self.static_mesh(&name, &finest.geometry, &entry.material, &[], &[]);
                self.attach(node, attachment);
            }
        }
    }

    fn emit_nodes(&mut self) {
        let graph = self.scene.graph();
        let node_count = self.nodes.order.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); node_count];
        let mut roots = Vec::new();
        let mut parent_of = vec![None; node_count];
        for (index, &id) in self.nodes.order.iter().enumerate() {
            let parent = graph.node(id).and_then(|n| n.parent);
            parent_of[index] = parent.and_then(|p| self.nodes.get(p));
            match parent_of[index] {
                Some(parent_index) => children[parent_index].push(index),
                None => roots.push(index),
            }
        }
        // glTF requires the joints of a skin to share a root node. Joint ancestors are appended
        // after the nodes they parent, so each root is found by walking up, not in `order`.
        let root_of = |mut index: usize| {
            while let Some(parent) = parent_of[index] {
                index = parent;
            }
            index
        };
        let split_skin = self.skins.iter().any(|(skeleton, _)| {
            let mut joint_roots = skeleton
                .joints
                .iter()
                .filter_map(|&joint| self.nodes.get(joint))
                .map(root_of);
            let first = joint_roots.next();
            joint_roots.any(|root| Some(root) != first)
        });
        for (extra, &(parent, _)) in self.extra_nodes.iter().enumerate() {
            children[parent].push(node_count + extra);
        }

        let with_attachment = |mut node: ImportedNode, attachment: Option<Attachment>| {
            if let Some(attachment) = attachment {
                node.mesh = Some(attachment.mesh);
                node.skin = attachment.skin;
            }
            node
        };
        for (index, node_children) in children.into_iter().enumerate() {
            let Some(source) = graph.node(self.nodes.order[index]) else {
                continue;
            };
            let mut transform = source.transform;
            transform.rotation = unit_rotation(transform.rotation);
            let node =
                ImportedNode::new(source.name.clone(), transform).with_children(node_children);
            self.builder
                .add_node(with_attachment(node, self.attachments[index]));
        }
        for (extra, &(parent, attachment)) in self.extra_nodes.iter().enumerate() {
            let parent_name = self.node_name(self.nodes.order[parent]);
            let node = ImportedNode::new(
                format!("{parent_name}_part_{}", extra + 1),
                crate::scene::Transform::IDENTITY,
            );
            self.builder
                .add_node(with_attachment(node, Some(attachment)));
        }
        if split_skin {
            let common = ImportedNode::new("skeleton_root", crate::scene::Transform::IDENTITY);
            roots = vec![self.builder.add_node(common.with_children(roots))];
        }
        self.builder.set_root_nodes(roots);
    }

    fn channel(&self, track: &KeyframeTrack) -> Option<ImportedAnimationChannel> {
        let node = self.nodes.get(track.target.node())?;
        // glTF key times are finite, not negative, and strictly increasing.
        let times = &track.times;
        if !times.first().is_some_and(|&t| t >= 0.0)
            || !times.last().is_some_and(|t| t.is_finite())
            || !times.windows(2).all(|pair| pair[0] < pair[1])
        {
            return None;
        }
        let (property, values, components) = match (track.target, &track.values) {
            (TrackTarget::Translation(_), TrackValues::Vec3(values)) => (
                ImportedChannelProperty::Translation,
                values.iter().flat_map(|v| v.to_array()).collect(),
                3,
            ),
            (TrackTarget::Scale(_), TrackValues::Vec3(values)) => (
                ImportedChannelProperty::Scale,
                values.iter().flat_map(|v| v.to_array()).collect(),
                3,
            ),
            (TrackTarget::Rotation(_), TrackValues::Quat(values)) => (
                ImportedChannelProperty::Rotation,
                values.iter().flat_map(|q| q.to_array()).collect(),
                4,
            ),
            (TrackTarget::MorphWeights(_), TrackValues::MorphWeights { stride, values }) => {
                // glTF fixes the weight count per keyframe to the target mesh's morph target count.
                let targets = self.attachments[node].map_or(0, |a| a.morph_targets);
                if *stride == 0 || *stride != targets {
                    return None;
                }
                (
                    ImportedChannelProperty::MorphWeights,
                    values.clone(),
                    *stride,
                )
            }
            _ => return None,
        };
        let (interpolation, per_key) = match track.interpolation {
            Interpolation::Step => (ImportedInterpolation::Step, 1),
            Interpolation::Linear => (ImportedInterpolation::Linear, 1),
            Interpolation::CubicSpline => (ImportedInterpolation::CubicSpline, 3),
        };
        let mut values: Vec<f32> = values;
        let keys = track.times.len();
        if property == ImportedChannelProperty::Rotation {
            // Cubic-spline keys are `[in-tangent, value, out-tangent]`: only the value is a rotation.
            let (quats, _) = values.as_chunks_mut::<4>();
            for quat in quats.iter_mut().skip(per_key / 2).step_by(per_key) {
                *quat = unit_rotation(Quat::from_array(*quat)).to_array();
            }
        }
        (values.len() == keys * components * per_key).then(|| {
            ImportedAnimationChannel::new(
                node,
                property,
                interpolation,
                track.times.clone(),
                values,
            )
        })
    }

    fn emit_clip(&mut self, clip: &AnimationClip) {
        let mut channels: Vec<ImportedAnimationChannel> = Vec::new();
        for channel in clip.tracks.iter().filter_map(|track| self.channel(track)) {
            // glTF allows one channel per node property; the first track for it wins.
            let target = (channel.target_node, channel.property);
            if !channels
                .iter()
                .any(|known| (known.target_node, known.property) == target)
            {
                channels.push(channel);
            }
        }
        if !channels.is_empty() {
            self.builder
                .add_animation(ImportedAnimation::new(clip.name.clone(), channels));
        }
    }
}
