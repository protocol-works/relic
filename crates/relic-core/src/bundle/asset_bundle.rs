//! Decoded in-memory [`AssetBundle`] container and zero-stall [`Scene`] instantiation.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
#[cfg(feature = "meshlets")]
use std::sync::Arc;

use super::bvh_scene::{BundlePrimitive, BundleScene, CookedBvh};
use super::container::{BundleReader, BundleWriter};
use super::wire::{HEADER_LEN, fnv1a_64};
use super::{BundleEntryKind, BundleError, MeshEncoding};
use crate::geometry::{Geometry, MeshData};
use crate::material::StandardMaterial;
use crate::scene::{NodeId, Transform};
use crate::texture::{Texture2D, TextureId};
use crate::world::{Mesh, Scene};

#[cfg(feature = "meshlets")]
use crate::meshlet::{MeshletDag, MeshletMesh};

/// Handles returned after instantiating an [`AssetBundle`] into a [`Scene`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BundleSceneInstance {
    /// Spawned root [`NodeId`]s in the target [`Scene`].
    pub root_nodes: Vec<NodeId>,
    /// Mapping from [`BundleScene::nodes`] index to its spawned [`NodeId`].
    pub node_map: Vec<Option<NodeId>>,
    /// Mapping from [`AssetBundle::textures`] ordinal to its registered [`TextureId`].
    pub textures: Vec<TextureId>,
}

/// Self-contained, decoded in-memory asset bundle ready for zero-stall [`Scene`] instantiation or
/// serialization to `.relicpack` bytes.
#[derive(Clone, Debug, Default)]
pub struct AssetBundle {
    pub(super) meshes: Vec<(String, MeshData)>,
    pub(super) mesh_encodings: Vec<MeshEncoding>,
    pub(super) textures: Vec<(String, Texture2D)>,
    pub(super) materials: Vec<(String, StandardMaterial)>,
    pub(super) bvhs: Vec<(String, CookedBvh)>,
    pub(super) scenes: Vec<BundleScene>,
    #[cfg(feature = "meshlets")]
    pub(super) meshlet_dags: Vec<(String, Arc<MeshletDag>)>,
}

impl AssetBundle {
    /// Creates an empty [`AssetBundle`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes and validates an entire `.relicpack` container from `bytes`, automatically
    /// hydrating pre-baked [`CookedBvh`] hierarchies onto matching [`MeshData`] entries.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        let reader = BundleReader::new(bytes)?;
        let toc_pos = reader.header.toc_offset as usize;
        let Some(payload_arena) = reader.bytes.get(HEADER_LEN..toc_pos) else {
            return Err(BundleError::UnexpectedEof);
        };
        let actual_fnv = fnv1a_64(payload_arena);
        if actual_fnv != reader.header.payload_fnv1a {
            return Err(BundleError::PayloadChecksumMismatch {
                expected: reader.header.payload_fnv1a,
                actual: actual_fnv,
            });
        }

        let mut bundle = Self::new();
        let mut bvh_by_name: HashMap<String, usize> = HashMap::new();

        for (i, entry) in reader.entries().iter().enumerate() {
            match entry.kind {
                BundleEntryKind::Mesh => {
                    let enc = MeshEncoding::from_u8(entry.flags).unwrap_or_default();
                    let mesh = reader.read_mesh(i)?;
                    bundle.meshes.push((entry.name.clone(), mesh));
                    bundle.mesh_encodings.push(enc);
                }
                BundleEntryKind::Texture => {
                    let tex = reader.read_texture(i)?;
                    bundle.textures.push((entry.name.clone(), tex));
                }
                BundleEntryKind::Material => {
                    let mat = reader.read_material(i)?;
                    bundle.materials.push((entry.name.clone(), mat));
                }
                BundleEntryKind::Bvh => {
                    let bvh = reader.read_bvh(i)?;
                    let ord = bundle.bvhs.len();
                    bvh_by_name.insert(entry.name.clone(), ord);
                    bundle.bvhs.push((entry.name.clone(), bvh));
                }
                BundleEntryKind::Scene => {
                    let scene = reader.read_scene(i)?;
                    bundle.scenes.push(scene);
                }
                BundleEntryKind::MeshletDag => {
                    #[cfg(feature = "meshlets")]
                    {
                        let dag = reader.read_meshlet_dag(i)?;
                        bundle
                            .meshlet_dags
                            .push((entry.name.clone(), Arc::new(dag)));
                    }
                    #[cfg(not(feature = "meshlets"))]
                    {
                        let _ = reader.inspect_meshlet_dag(i)?;
                    }
                }
            }
        }

        bundle.hydrate_mesh_bvhs(&bvh_by_name)?;
        bundle.validate_scene_links()?;
        Ok(bundle)
    }

    fn hydrate_mesh_bvhs(
        &mut self,
        bvh_by_name: &HashMap<String, usize>,
    ) -> Result<(), BundleError> {
        let mut mesh_to_bvh: Vec<Option<usize>> = vec![None; self.meshes.len()];
        for scene in &self.scenes {
            for node in &scene.nodes {
                for prim in &node.primitives {
                    let mi = prim.mesh_index as usize;
                    if let (Some(slot), Some(bi)) = (mesh_to_bvh.get_mut(mi), prim.bvh_index) {
                        *slot = Some(bi as usize);
                    }
                }
            }
        }
        for (mi, (mname, _)) in self.meshes.iter().enumerate() {
            if mesh_to_bvh[mi].is_none()
                && let Some(&bi) = bvh_by_name.get(mname)
            {
                mesh_to_bvh[mi] = Some(bi);
            }
        }
        for (mi, maybe_bi) in mesh_to_bvh.into_iter().enumerate() {
            let Some(bi) = maybe_bi else {
                continue;
            };
            let Some((_, cooked)) = self.bvhs.get(bi) else {
                return Err(BundleError::CorruptPayload {
                    kind: BundleEntryKind::Scene,
                    detail: format!("scene references missing bvh_index {bi}"),
                });
            };
            cooked.attach_to_mesh(&mut self.meshes[mi].1)?;
        }
        Ok(())
    }

    fn validate_scene_links(&self) -> Result<(), BundleError> {
        for scene in &self.scenes {
            for node in &scene.nodes {
                for prim in &node.primitives {
                    if (prim.mesh_index as usize) >= self.meshes.len() {
                        return Err(BundleError::CorruptPayload {
                            kind: BundleEntryKind::Scene,
                            detail: format!(
                                "primitive mesh_index {} out of bounds ({} meshes)",
                                prim.mesh_index,
                                self.meshes.len()
                            ),
                        });
                    }
                    if let Some(mat_i) = prim.material_index
                        && (mat_i as usize) >= self.materials.len()
                    {
                        return Err(BundleError::CorruptPayload {
                            kind: BundleEntryKind::Scene,
                            detail: format!(
                                "primitive material_index {mat_i} out of bounds ({} materials)",
                                self.materials.len()
                            ),
                        });
                    }
                    if let Some(bvh_i) = prim.bvh_index
                        && (bvh_i as usize) >= self.bvhs.len()
                    {
                        return Err(BundleError::CorruptPayload {
                            kind: BundleEntryKind::Scene,
                            detail: format!(
                                "primitive bvh_index {bvh_i} out of bounds ({} bvhs)",
                                self.bvhs.len()
                            ),
                        });
                    }
                    #[cfg(feature = "meshlets")]
                    if let Some(dag_i) = prim.meshlet_dag_index
                        && (dag_i as usize) >= self.meshlet_dags.len()
                    {
                        return Err(BundleError::CorruptPayload {
                            kind: BundleEntryKind::Scene,
                            detail: format!(
                                "primitive meshlet_dag_index {dag_i} out of bounds ({} dags)",
                                self.meshlet_dags.len()
                            ),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Reads and validates a `.relicpack` file from `path`.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, BundleError> {
        let bytes = fs::read(path.as_ref()).map_err(|e| BundleError::Io(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    /// Serializes this [`AssetBundle`] into deterministic `.relicpack` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, BundleError> {
        let mut writer = BundleWriter::new();
        for (i, (name, mesh)) in self.meshes.iter().enumerate() {
            let enc = self.mesh_encodings.get(i).copied().unwrap_or_default();
            writer.add_mesh_encoded(name.clone(), mesh, enc);
        }
        for (name, tex) in &self.textures {
            writer.add_texture(name.clone(), tex);
        }
        for (name, mat) in &self.materials {
            writer.add_material(name.clone(), mat);
        }
        for (name, bvh) in &self.bvhs {
            writer.add_bvh(name.clone(), bvh);
        }
        #[cfg(feature = "meshlets")]
        for (name, dag) in &self.meshlet_dags {
            writer.add_meshlet_dag(name.clone(), dag);
        }
        for (si, scene) in self.scenes.iter().enumerate() {
            let sname = if scene.name.is_empty() {
                format!("scene_{si}")
            } else {
                scene.name.clone()
            };
            writer.add_scene(sname, scene);
        }
        writer.finish()
    }

    /// Serializes and writes this [`AssetBundle`] to `path`, returning the written byte count.
    pub fn write_to_path(&self, path: impl AsRef<Path>) -> Result<usize, BundleError> {
        let bytes = self.to_bytes()?;
        let len = bytes.len();
        fs::write(path.as_ref(), bytes).map_err(|e| BundleError::Io(e.to_string()))?;
        Ok(len)
    }

    /// Named [`MeshData`] entries in this bundle.
    #[inline]
    pub fn meshes(&self) -> &[(String, MeshData)] {
        &self.meshes
    }

    /// Looks up a [`MeshData`] by entry name.
    pub fn mesh_by_name(&self, name: &str) -> Option<&MeshData> {
        self.meshes
            .iter()
            .find_map(|(n, m)| (n == name).then_some(m))
    }

    /// Named [`Texture2D`] entries in this bundle.
    #[inline]
    pub fn textures(&self) -> &[(String, Texture2D)] {
        &self.textures
    }

    /// Looks up a [`Texture2D`] by entry name.
    pub fn texture_by_name(&self, name: &str) -> Option<&Texture2D> {
        self.textures
            .iter()
            .find_map(|(n, t)| (n == name).then_some(t))
    }

    /// Named [`StandardMaterial`] entries in this bundle.
    #[inline]
    pub fn materials(&self) -> &[(String, StandardMaterial)] {
        &self.materials
    }

    /// Looks up a [`StandardMaterial`] by entry name.
    pub fn material_by_name(&self, name: &str) -> Option<&StandardMaterial> {
        self.materials
            .iter()
            .find_map(|(n, m)| (n == name).then_some(m))
    }

    /// Named pre-baked [`CookedBvh`] hierarchies in this bundle.
    #[inline]
    pub fn bvhs(&self) -> &[(String, CookedBvh)] {
        &self.bvhs
    }

    /// Looks up a pre-baked [`CookedBvh`] by entry name.
    pub fn bvh_by_name(&self, name: &str) -> Option<&CookedBvh> {
        self.bvhs.iter().find_map(|(n, b)| (n == name).then_some(b))
    }

    /// Scene-graph hierarchy descriptors stored in this bundle.
    #[inline]
    pub fn scenes(&self) -> &[BundleScene] {
        &self.scenes
    }

    /// Named pre-baked [`MeshletDag`] entries in this bundle (`--features meshlets`).
    #[cfg(feature = "meshlets")]
    #[inline]
    pub fn meshlet_dags(&self) -> &[(String, Arc<MeshletDag>)] {
        &self.meshlet_dags
    }

    /// Looks up a pre-baked [`MeshletDag`] by entry name (`--features meshlets`).
    #[cfg(feature = "meshlets")]
    pub fn meshlet_dag_by_name(&self, name: &str) -> Option<&Arc<MeshletDag>> {
        self.meshlet_dags
            .iter()
            .find_map(|(n, d)| (n == name).then_some(d))
    }

    /// Registers all textures in `scene` and spawns the default [`BundleScene`] hierarchy as
    /// standard [`Mesh`] nodes (with pre-warmed AABBs and pre-baked [`CookedBvh`]s already cached).
    pub fn instantiate_into(&self, scene: &mut Scene) -> BundleSceneInstance {
        self.instantiate_inner(scene, false)
    }

    /// Registers all textures in `scene` and spawns primitives carrying a pre-baked [`MeshletDag`]
    /// as [`MeshletMesh`] entries (falling back to standard [`Mesh`] nodes for primitives without
    /// a meshlet DAG).
    #[cfg(feature = "meshlets")]
    pub fn instantiate_meshlets_into(&self, scene: &mut Scene) -> BundleSceneInstance {
        self.instantiate_inner(scene, true)
    }

    fn instantiate_inner(&self, scene: &mut Scene, prefer_meshlets: bool) -> BundleSceneInstance {
        #[cfg(not(feature = "meshlets"))]
        let _ = prefer_meshlets;

        let textures: Vec<TextureId> = self
            .textures
            .iter()
            .map(|(_, tex)| scene.add_texture(tex.clone()))
            .collect();

        let remapped_materials: Vec<StandardMaterial> = self
            .materials
            .iter()
            .map(|(_, mat)| remap_material_textures(*mat, &textures))
            .collect();

        let Some(bscene) = self.scenes.first() else {
            let mut root_nodes = Vec::with_capacity(self.meshes.len());
            for (mi, (name, mesh)) in self.meshes.iter().enumerate() {
                let mat = remapped_materials.get(mi).copied().unwrap_or_default();
                #[cfg(feature = "meshlets")]
                if prefer_meshlets && let Some((_, dag)) = self.meshlet_dags.get(mi) {
                    let id = scene.add_meshlet_mesh(
                        MeshletMesh::new(Arc::clone(dag), mat).with_name(name.clone()),
                    );
                    root_nodes.push(id);
                    continue;
                }
                let id = scene.add_mesh(
                    Mesh::new(Geometry::custom(mesh.clone()), mat).with_name(name.clone()),
                );
                root_nodes.push(id);
            }
            return BundleSceneInstance {
                root_nodes,
                node_map: Vec::new(),
                textures,
            };
        };

        let mut node_map = vec![None; bscene.nodes.len()];
        let mut root_nodes = Vec::with_capacity(bscene.roots.len());
        for &root_idx in &bscene.roots {
            if let Some(id) = self.spawn_bundle_node(
                bscene,
                root_idx as usize,
                None,
                scene,
                &remapped_materials,
                &mut node_map,
                prefer_meshlets,
            ) {
                root_nodes.push(id);
            }
        }
        BundleSceneInstance {
            root_nodes,
            node_map,
            textures,
        }
    }

    fn spawn_bundle_node(
        &self,
        bscene: &BundleScene,
        idx: usize,
        parent: Option<NodeId>,
        scene: &mut Scene,
        materials: &[StandardMaterial],
        node_map: &mut [Option<NodeId>],
        prefer_meshlets: bool,
    ) -> Option<NodeId> {
        let node = bscene.nodes.get(idx)?;
        let label = if node.name.is_empty() {
            format!("bundle_node_{idx}")
        } else {
            node.name.clone()
        };

        let node_id = if node.primitives.len() == 1 {
            let prim = &node.primitives[0];
            self.spawn_single_primitive(
                prim,
                &label,
                node.transform,
                parent,
                scene,
                materials,
                prefer_meshlets,
            )?
        } else {
            let group_id = match parent {
                Some(p) => scene.add_group_to(p, label.clone(), node.transform),
                None => scene.add_group(label.clone(), node.transform),
            };
            for (pi, prim) in node.primitives.iter().enumerate() {
                let plabel = format!("{label}_prim_{pi}");
                let _ = self.spawn_single_primitive(
                    prim,
                    &plabel,
                    Transform::IDENTITY,
                    Some(group_id),
                    scene,
                    materials,
                    prefer_meshlets,
                );
            }
            group_id
        };

        node_map[idx] = Some(node_id);
        for &child_idx in &node.children {
            let _ = self.spawn_bundle_node(
                bscene,
                child_idx as usize,
                Some(node_id),
                scene,
                materials,
                node_map,
                prefer_meshlets,
            );
        }
        Some(node_id)
    }

    fn spawn_single_primitive(
        &self,
        prim: &BundlePrimitive,
        label: &str,
        transform: Transform,
        parent: Option<NodeId>,
        scene: &mut Scene,
        materials: &[StandardMaterial],
        prefer_meshlets: bool,
    ) -> Option<NodeId> {
        #[cfg(not(feature = "meshlets"))]
        let _ = prefer_meshlets;

        let mat = prim
            .material_index
            .and_then(|mi| materials.get(mi as usize).copied())
            .unwrap_or_default();

        #[cfg(feature = "meshlets")]
        if prefer_meshlets
            && let Some(di) = prim.meshlet_dag_index
            && let Some((_, dag)) = self.meshlet_dags.get(di as usize)
        {
            let mm = MeshletMesh::new(Arc::clone(dag), mat)
                .with_name(label.to_owned())
                .with_transform(transform);
            let id = match parent {
                Some(p) => scene.add_meshlet_mesh_to(p, mm),
                None => scene.add_meshlet_mesh(mm),
            };
            return Some(id);
        }

        let (_, mesh) = self.meshes.get(prim.mesh_index as usize)?;
        let m = Mesh::new(Geometry::custom(mesh.clone()), mat)
            .with_name(label.to_owned())
            .with_transform(transform);
        let id = match parent {
            Some(p) => scene.add_mesh_to(p, m),
            None => scene.add_mesh(m),
        };
        Some(id)
    }
}

fn remap_material_textures(mut mat: StandardMaterial, map: &[TextureId]) -> StandardMaterial {
    let resolve = |slot: Option<TextureId>| slot.and_then(|id| map.get(id.index()).copied());
    mat.albedo_map = resolve(mat.albedo_map);
    mat.normal_map = resolve(mat.normal_map);
    mat.roughness_map = resolve(mat.roughness_map);
    mat.emissive_map = resolve(mat.emissive_map);
    mat.ao_map = resolve(mat.ao_map);
    if let Some(mut dm) = mat.detail_map {
        if let Some(&new_id) = map.get(dm.texture.index()) {
            dm.texture = new_id;
            mat.detail_map = Some(dm);
        } else {
            mat.detail_map = None;
        }
    }
    mat
}
