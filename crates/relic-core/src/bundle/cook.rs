//! Offline Wavefront `.obj` and glTF 2.0 / `.glb` cookers producing [`AssetBundle`] containers.

use std::collections::HashMap;
#[cfg(feature = "meshlets")]
use std::sync::Arc;

use super::BundleCookOptions;
use super::asset_bundle::AssetBundle;
use super::bvh_scene::{BundleNode, BundlePrimitive, BundleScene, CookedBvh};
use crate::assets::{GltfAsset, ObjAsset};
use crate::material::StandardMaterial;
use crate::scene::Transform;
use crate::texture::TextureId;

#[cfg(feature = "meshlets")]
use crate::meshlet::build_meshlet_dag;

impl AssetBundle {
    /// Cooks a Wavefront [`ObjAsset`] into an [`AssetBundle`] with pre-baked BVHs, materials,
    /// scene hierarchy, and optional `MeshletDag`s.
    #[must_use]
    pub fn cook_obj(obj: &ObjAsset, options: &BundleCookOptions) -> Self {
        let mut bundle = Self::new();
        let mut mat_ordinals: HashMap<String, u32> = HashMap::new();
        let mut mat_names: Vec<(String, StandardMaterial)> =
            obj.materials.iter().map(|(k, v)| (k.clone(), *v)).collect();
        mat_names.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, mat) in mat_names {
            let ord = bundle.materials.len() as u32;
            mat_ordinals.insert(name.clone(), ord);
            bundle.materials.push((name, mat));
        }

        let mut nodes = Vec::with_capacity(obj.submeshes.len());
        let mut roots = Vec::with_capacity(obj.submeshes.len());
        for (idx, sub) in obj.submeshes.iter().enumerate() {
            let mut mesh = sub.mesh.clone();
            if options.optimize_vertex_cache {
                mesh.optimize_vertex_cache();
            }
            let entry_name = unique_name(&sub.name, "submesh", idx, &bundle.meshes);
            let bvh_index = options.bake_bvh.then(|| {
                let cooked = CookedBvh::from_mesh(&mesh);
                let ord = bundle.bvhs.len() as u32;
                bundle.bvhs.push((entry_name.clone(), cooked));
                ord
            });
            #[cfg(feature = "meshlets")]
            let dag_index = options.bake_meshlets.then(|| {
                let dag = Arc::new(build_meshlet_dag(&mesh));
                let ord = bundle.meshlet_dags.len() as u32;
                bundle.meshlet_dags.push((entry_name.clone(), dag));
                ord
            });
            #[cfg(not(feature = "meshlets"))]
            let dag_index: Option<u32> = None;

            let mesh_ord = bundle.meshes.len() as u32;
            bundle.meshes.push((entry_name.clone(), mesh));
            bundle.mesh_encodings.push(options.mesh_encoding);

            let mat_ord = sub
                .material_name
                .as_deref()
                .and_then(|m| mat_ordinals.get(m).copied());
            let prim = BundlePrimitive {
                mesh_index: mesh_ord,
                material_index: mat_ord,
                bvh_index,
                meshlet_dag_index: dag_index,
            };
            let node_idx = nodes.len() as u32;
            nodes
                .push(BundleNode::new(entry_name, Transform::IDENTITY).with_primitives(vec![prim]));
            roots.push(node_idx);
        }

        bundle.scenes.push(BundleScene {
            name: String::from("default"),
            roots,
            nodes,
        });
        bundle
    }

    /// Cooks a decoded glTF 2.0 / GLB [`GltfAsset`] into an [`AssetBundle`], preserving its
    /// textures, PBR materials, `u16`-safe primitive meshes, node transform hierarchy, pre-baked
    /// BVHs, and optional `MeshletDag`s.
    #[must_use]
    pub fn cook_gltf(gltf: &GltfAsset, options: &BundleCookOptions) -> Self {
        let mut bundle = Self::new();

        // 1. Register decoded textures and build glTF-texture -> bundle TextureId mapping.
        let mut tex_remap: Vec<Option<TextureId>> = Vec::with_capacity(gltf.textures.len());
        for (ti, imp_tex) in gltf.textures.iter().enumerate() {
            if let Some(tex2d) = &imp_tex.texture
                && tex2d.has_pixels()
            {
                let ord = bundle.textures.len() as u32;
                let tname = unique_name(&imp_tex.name, "tex", ti, &bundle.textures);
                bundle.textures.push((tname, tex2d.clone()));
                tex_remap.push(Some(TextureId::from_raw(ord)));
            } else {
                tex_remap.push(None);
            }
        }

        // 2. Convert ImportedMaterials into StandardMaterials referencing bundle TextureIds.
        for (mi, imp_mat) in gltf.materials.iter().enumerate() {
            let std_mat = imp_mat.to_standard_material(&tex_remap);
            let mname = unique_name(&imp_mat.name, "mat", mi, &bundle.materials);
            bundle.materials.push((mname, std_mat));
        }

        // 3. Cook each ImportedMesh's primitives once so multiple glTF nodes instancing the same
        //    mesh share the cooked MeshData, CookedBvh, and MeshletDag ordinals.
        let mut mesh_prims: Vec<Vec<BundlePrimitive>> = Vec::with_capacity(gltf.meshes.len());
        for (mi, imp_mesh) in gltf.meshes.iter().enumerate() {
            let mut prim_list = Vec::with_capacity(imp_mesh.primitives.len());
            for (pi, prim) in imp_mesh.primitives.iter().enumerate() {
                let mut mesh = prim.mesh.clone();
                if options.optimize_vertex_cache {
                    mesh.optimize_vertex_cache();
                }
                let base_label = if imp_mesh.name.is_empty() {
                    format!("mesh_{mi}_prim_{pi}")
                } else if imp_mesh.primitives.len() == 1 {
                    imp_mesh.name.clone()
                } else {
                    format!("{}_prim_{pi}", imp_mesh.name)
                };
                let entry_name =
                    unique_name(&base_label, "mesh", bundle.meshes.len(), &bundle.meshes);

                let bvh_index = options.bake_bvh.then(|| {
                    let cooked = CookedBvh::from_mesh(&mesh);
                    let ord = bundle.bvhs.len() as u32;
                    bundle.bvhs.push((entry_name.clone(), cooked));
                    ord
                });
                #[cfg(feature = "meshlets")]
                let dag_index = options.bake_meshlets.then(|| {
                    let dag = Arc::new(build_meshlet_dag(&mesh));
                    let ord = bundle.meshlet_dags.len() as u32;
                    bundle.meshlet_dags.push((entry_name.clone(), dag));
                    ord
                });
                #[cfg(not(feature = "meshlets"))]
                let dag_index: Option<u32> = None;

                let mesh_ord = bundle.meshes.len() as u32;
                bundle.meshes.push((entry_name, mesh));
                bundle.mesh_encodings.push(options.mesh_encoding);

                let mat_ord = prim
                    .material
                    .filter(|&idx| idx < bundle.materials.len())
                    .map(|idx| idx as u32);
                prim_list.push(BundlePrimitive {
                    mesh_index: mesh_ord,
                    material_index: mat_ord,
                    bvh_index,
                    meshlet_dag_index: dag_index,
                });
            }
            mesh_prims.push(prim_list);
        }

        // 4. Convert the active glTF scene hierarchy into a cycle-free BundleScene forest.
        let gltf_roots: Vec<usize> = if let Some(si) = gltf.default_scene
            && let Some(sc) = gltf.scenes.get(si)
        {
            sc.nodes.clone()
        } else if let Some(sc) = gltf.scenes.first() {
            sc.nodes.clone()
        } else {
            let mut is_child = vec![false; gltf.nodes.len()];
            for n in &gltf.nodes {
                for &c in &n.children {
                    if let Some(slot) = is_child.get_mut(c) {
                        *slot = true;
                    }
                }
            }
            (0..gltf.nodes.len()).filter(|&i| !is_child[i]).collect()
        };

        let mut visited = vec![false; gltf.nodes.len()];
        let mut nodes = Vec::with_capacity(gltf.nodes.len());
        let mut roots = Vec::new();
        for root_idx in gltf_roots {
            if let Some(b_idx) =
                append_gltf_node_tree(gltf, root_idx, &mesh_prims, &mut visited, &mut nodes)
            {
                roots.push(b_idx);
            }
        }
        bundle.scenes.push(BundleScene {
            name: String::from("default"),
            roots,
            nodes,
        });
        bundle
    }
}

fn unique_name<T>(
    raw: &str,
    fallback_prefix: &str,
    ordinal: usize,
    existing: &[(String, T)],
) -> String {
    let base = if raw.is_empty() {
        format!("{fallback_prefix}_{ordinal}")
    } else {
        raw.to_owned()
    };
    if !existing.iter().any(|(n, _)| n == &base) {
        return base;
    }
    let mut suffix = 1_usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if !existing.iter().any(|(n, _)| n == &candidate) {
            return candidate;
        }
        suffix += 1;
    }
}

fn append_gltf_node_tree(
    gltf: &GltfAsset,
    node_idx: usize,
    mesh_prims: &[Vec<BundlePrimitive>],
    visited: &mut [bool],
    out_nodes: &mut Vec<BundleNode>,
) -> Option<u32> {
    if node_idx >= gltf.nodes.len() || visited[node_idx] {
        return None;
    }
    visited[node_idx] = true;
    let gnode = &gltf.nodes[node_idx];
    let my_idx = out_nodes.len() as u32;
    let primitives = gnode
        .mesh
        .and_then(|mi| mesh_prims.get(mi))
        .cloned()
        .unwrap_or_default();
    out_nodes.push(BundleNode {
        name: gnode.name.clone(),
        transform: gnode.transform,
        children: Vec::new(),
        primitives,
    });
    let mut children = Vec::with_capacity(gnode.children.len());
    for &c_idx in &gnode.children {
        if let Some(child_b_idx) =
            append_gltf_node_tree(gltf, c_idx, mesh_prims, visited, out_nodes)
        {
            children.push(child_b_idx);
        }
    }
    out_nodes[my_idx as usize].children = children;
    Some(my_idx)
}
