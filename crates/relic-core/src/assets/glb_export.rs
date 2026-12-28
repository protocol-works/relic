//! In-memory binary glTF 2.0 / `.glb` container builder ([`GlbBuilder`]).

use glam::Mat4;

use super::glb_writer::{
    GlbBinWriter, assemble_top_level_json, serialize_animations, serialize_materials,
    serialize_meshes, serialize_nodes, serialize_skins, serialize_textures,
};
use super::image::encode_raw_rgba8_image;
use super::types::{
    ImportedAnimation, ImportedMaterial, ImportedMesh, ImportedMorphTarget, ImportedNode,
    ImportedPrimitive, ImportedSkin,
};
use super::{GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GLB_VERSION_2};
use crate::geometry::MeshData;
use crate::material::StandardMaterial;
use crate::scene::Transform;
use crate::texture::{Texture2D, TextureFilter, TextureWrap};

#[derive(Clone, Debug)]
pub(super) struct GlbNodeEntry {
    pub(super) node: ImportedNode,
    pub(super) raw_matrix: Option<Mat4>,
}

#[derive(Clone, Debug)]
pub(super) struct GlbTextureEntry {
    pub(super) name: String,
    pub(super) mime_type: String,
    pub(super) bytes: Vec<u8>,
    pub(super) wrap: TextureWrap,
    pub(super) filter: TextureFilter,
}

/// Ergonomic in-memory glTF 2.0 / `.glb` container synthesizer for meshes, PBR materials,
/// [`Texture2D`] maps, hierarchy nodes (TRS or column-major `matrix`), skins, morph targets, and
/// keyframe animations.
#[derive(Clone, Debug, Default)]
pub struct GlbBuilder {
    textures: Vec<GlbTextureEntry>,
    materials: Vec<ImportedMaterial>,
    meshes: Vec<ImportedMesh>,
    nodes: Vec<GlbNodeEntry>,
    root_nodes: Option<Vec<usize>>,
    skins: Vec<ImportedSkin>,
    animations: Vec<ImportedAnimation>,
}

impl GlbBuilder {
    /// Creates an empty `.glb` asset builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes a CPU [`Texture2D`] (preserving pixel data, [`TextureWrap`], and [`TextureFilter`])
    /// into the binary buffer and returns its glTF texture index.
    pub fn add_texture(&mut self, texture: &Texture2D) -> usize {
        self.add_raw_texture(
            "",
            "image/x-rgba8",
            encode_raw_rgba8_image(texture),
            texture.wrap(),
            texture.filter(),
        )
    }

    /// Adds a raw encoded texture image with `mime_type`, `wrap`, and `filter`, returning its glTF texture index.
    pub fn add_raw_texture(
        &mut self,
        name: impl Into<String>,
        mime_type: impl Into<String>,
        bytes: Vec<u8>,
        wrap: TextureWrap,
        filter: TextureFilter,
    ) -> usize {
        let idx = self.textures.len();
        self.textures.push(GlbTextureEntry {
            name: name.into(),
            mime_type: mime_type.into(),
            bytes,
            wrap,
            filter,
        });
        idx
    }

    /// Appends a PBR [`ImportedMaterial`] and returns its material index.
    pub fn add_material(&mut self, material: ImportedMaterial) -> usize {
        let idx = self.materials.len();
        self.materials.push(material);
        idx
    }

    /// Converts a Relic [`StandardMaterial`] into an [`ImportedMaterial`] and returns its material index.
    pub fn add_standard_material(
        &mut self,
        name: impl Into<String>,
        mat: &StandardMaterial,
    ) -> usize {
        self.add_material(ImportedMaterial::from_standard_material(name, mat))
    }

    /// Appends a single-primitive static [`MeshData`] and returns its glTF mesh index.
    pub fn add_mesh(
        &mut self,
        name: impl Into<String>,
        mesh: MeshData,
        material: Option<usize>,
    ) -> usize {
        self.add_imported_mesh(ImportedMesh {
            name: name.into(),
            primitives: vec![ImportedPrimitive {
                mesh,
                material,
                skin_joints: Vec::new(),
                skin_weights: Vec::new(),
                morph_targets: Vec::new(),
            }],
            weights: Vec::new(),
        })
    }

    /// Appends a single-primitive mesh with optional skinning (`JOINTS_0`/`WEIGHTS_0`) and morph targets,
    /// returning its glTF mesh index.
    pub fn add_skinned_mesh(
        &mut self,
        name: impl Into<String>,
        mesh: MeshData,
        material: Option<usize>,
        skin_joints: Vec<[u16; 4]>,
        skin_weights: Vec<[f32; 4]>,
        morph_targets: Vec<ImportedMorphTarget>,
        morph_weights: Vec<f32>,
    ) -> usize {
        self.add_imported_mesh(ImportedMesh {
            name: name.into(),
            primitives: vec![ImportedPrimitive {
                mesh,
                material,
                skin_joints,
                skin_weights,
                morph_targets,
            }],
            weights: morph_weights,
        })
    }

    /// Appends an [`ImportedMesh`] (supporting multiple primitives, skinning, and morph targets)
    /// and returns its glTF mesh index.
    pub fn add_imported_mesh(&mut self, mesh: ImportedMesh) -> usize {
        let idx = self.meshes.len();
        self.meshes.push(mesh);
        idx
    }

    /// Appends a TRS [`ImportedNode`] and returns its glTF node index.
    pub fn add_node(&mut self, node: ImportedNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(GlbNodeEntry {
            node,
            raw_matrix: None,
        });
        idx
    }

    /// Appends a node serialized with a 16-float column-major `"matrix"` property and returns its glTF node index.
    pub fn add_matrix_node(
        &mut self,
        name: impl Into<String>,
        matrix: Mat4,
        mesh: Option<usize>,
        children: Vec<usize>,
    ) -> usize {
        let idx = self.nodes.len();
        let mut node = ImportedNode::new(name, Transform::IDENTITY).with_children(children);
        node.mesh = mesh;
        self.nodes.push(GlbNodeEntry {
            node,
            raw_matrix: Some(matrix),
        });
        idx
    }

    /// Explicitly sets the root node indices for scene `0` (defaults to all parentless nodes).
    pub fn set_root_nodes(&mut self, root_nodes: Vec<usize>) {
        self.root_nodes = Some(root_nodes);
    }

    /// Appends a skeletal [`ImportedSkin`] and returns its glTF skin index.
    pub fn add_skin(&mut self, skin: ImportedSkin) -> usize {
        let idx = self.skins.len();
        self.skins.push(skin);
        idx
    }

    /// Appends an [`ImportedAnimation`] clip and returns its glTF animation index.
    pub fn add_animation(&mut self, animation: ImportedAnimation) -> usize {
        let idx = self.animations.len();
        self.animations.push(animation);
        idx
    }

    /// Serializes the configured asset into a standalone `.gltf` JSON string embedding its binary
    /// buffer as an RFC-4648 `data:application/octet-stream;base64,...` URI.
    pub fn build_gltf_embedded(&self) -> String {
        let (json, _) = self.serialize_parts(true);
        json
    }

    /// Serializes the configured asset into a spec-compliant binary `.glb` v2 byte buffer.
    pub fn build(&self) -> Vec<u8> {
        let (mut json, mut bin) = self.serialize_parts(false);
        while !json.len().is_multiple_of(4) {
            json.push(' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let has_bin = !bin.is_empty();
        let total_len = 12 + 8 + json.len() + if has_bin { 8 + bin.len() } else { 0 };
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());

        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(json.as_bytes());

        if has_bin {
            out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&bin);
        }
        out
    }

    fn serialize_parts(&self, embed_data_uri: bool) -> (String, Vec<u8>) {
        let mut writer = GlbBinWriter::new();

        let (images_json, samplers_json, textures_json) =
            serialize_textures(&self.textures, &mut writer);
        let (materials_json, extensions_used) = serialize_materials(&self.materials);
        let meshes_json = serialize_meshes(&self.meshes, &mut writer);
        let skins_json = serialize_skins(&self.skins, &mut writer);
        let anims_json = serialize_animations(&self.animations, &mut writer);
        let nodes_json = serialize_nodes(&self.nodes);
        let roots_str = self.serialize_root_nodes();

        let json = assemble_top_level_json(
            &writer,
            embed_data_uri,
            &extensions_used,
            &images_json,
            &samplers_json,
            &textures_json,
            &materials_json,
            &meshes_json,
            &nodes_json,
            &roots_str,
            &skins_json,
            &anims_json,
        );
        (json, writer.bin)
    }

    fn serialize_root_nodes(&self) -> Vec<String> {
        let roots: Vec<usize> = match &self.root_nodes {
            Some(explicit) => explicit.clone(),
            None => {
                let mut is_child = vec![false; self.nodes.len()];
                for entry in &self.nodes {
                    for &c in &entry.node.children {
                        if let Some(slot) = is_child.get_mut(c) {
                            *slot = true;
                        }
                    }
                }
                (0..self.nodes.len()).filter(|&i| !is_child[i]).collect()
            }
        };
        roots.iter().map(usize::to_string).collect()
    }
}
