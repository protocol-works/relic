//! `.relicpack` [`AssetBundle`] cell-spawning bridge anchored at a double-precision
//! [`WorldOrigin`].

use crate::bundle::{AssetBundle, BundleScene};
use crate::geometry::Geometry;
use crate::material::StandardMaterial;
use crate::origin::WorldOrigin;
use crate::scene::{NodeId, Transform};
use crate::world::{Group, Mesh, Scene};

/// Spawns a named entry (`entry_name`) from a decoded `.relicpack` [`AssetBundle`] into `scene`
/// under a new root group anchored at double-precision `origin`.
///
/// Looks up a matching [`BundleScene`] by `name` first, falling back to a named [`crate::MeshData`]
/// entry (paired with a matching material name or [`StandardMaterial::default`]). Returns `None`
/// if neither exists in `bundle`.
pub fn spawn_bundle_entry_anchored(
    bundle: &AssetBundle,
    entry_name: &str,
    scene: &mut Scene,
    origin: WorldOrigin,
) -> Option<NodeId> {
    if let Some(bscene) = bundle.scenes().iter().find(|s| s.name == entry_name) {
        let root = scene.add_group_with_origin(entry_name, origin, Transform::IDENTITY);
        spawn_bundle_scene_under(bundle, bscene, scene, root);
        return Some(root);
    }

    let mesh_data = bundle.mesh_by_name(entry_name)?;
    let mat = bundle
        .material_by_name(entry_name)
        .copied()
        .unwrap_or_default();
    let root = scene.add_group_with_origin(entry_name, origin, Transform::IDENTITY);
    let _ = scene.add_mesh_to(
        root,
        Mesh::new(Geometry::custom(mesh_data.clone()), mat).with_name(entry_name),
    );
    Some(root)
}

fn spawn_bundle_scene_under(
    bundle: &AssetBundle,
    bscene: &BundleScene,
    scene: &mut Scene,
    anchor_group: Group,
) {
    for &root_idx in &bscene.roots {
        spawn_node_recursive(bundle, bscene, root_idx as usize, anchor_group, scene);
    }
}

fn spawn_node_recursive(
    bundle: &AssetBundle,
    bscene: &BundleScene,
    node_idx: usize,
    parent: Group,
    scene: &mut Scene,
) {
    let Some(bnode) = bscene.nodes.get(node_idx) else {
        return;
    };
    let group = scene.add_group_to(parent, bnode.name.clone(), bnode.transform);
    for prim in &bnode.primitives {
        let Some((_, mesh_data)) = bundle.meshes().get(prim.mesh_index as usize) else {
            continue;
        };
        let mat = prim
            .material_index
            .and_then(|mi| bundle.materials().get(mi as usize))
            .map_or_else(StandardMaterial::default, |(_, m)| *m);
        let _ = scene.add_mesh_to(
            group,
            Mesh::new(Geometry::custom(mesh_data.clone()), mat).with_name(bnode.name.clone()),
        );
    }
    for &child_idx in &bnode.children {
        let ci = child_idx as usize;
        if ci > node_idx {
            spawn_node_recursive(bundle, bscene, ci, group, scene);
        }
    }
}
