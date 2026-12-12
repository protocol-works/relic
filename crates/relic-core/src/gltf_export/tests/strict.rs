//! Scenes Relic accepts but glTF does not: the exporter has to write a valid file anyway.

use super::*;

/// A two-triangle strip bound to the first two joints of `skeleton`.
fn strip(skeleton: Skeleton) -> SkinnedMesh {
    let vertices = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]].map(|[x, y]| Vertex {
        pos: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [x, y],
    });
    let mesh = MeshData::new(vertices.to_vec(), vec![0, 1, 2, 1, 3, 2]);
    let joints = vec![[0u16, 1, 0, 0]; 4];
    let weights = vec![[0.5, 0.5, 0.0, 0.0]; 4];
    SkinnedMesh::new(mesh, joints, weights, skeleton, StandardMaterial::copper()).with_name("strip")
}

/// [`strip`] for a one-joint skeleton.
fn strip_on(skeleton: Skeleton) -> SkinnedMesh {
    let mut mesh = strip(skeleton);
    mesh.joints = vec![[0u16; 4]; 4].into();
    mesh
}

fn cube(name: &str) -> Mesh {
    Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), StandardMaterial::gold()).with_name(name)
}

/// `body` (a mesh) → `armature` → `lower` → `upper` (a mesh that is also a joint), plus a skinned
/// strip at the top level that uses `lower` and `upper` as its joints.
fn character() -> (Scene, [NodeId; 3]) {
    let mut scene = Scene::new();
    let body = scene.add_mesh(cube("body"));
    let armature = scene.add_group_to(body, "armature", Transform::from_xyz(0.5, 0.0, 0.0));
    let lower = scene.add_group_to(armature, "lower", Transform::IDENTITY);
    let upper = scene.add_mesh_to(lower, cube("upper"));
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(vec![lower, upper], &world);
    let skinned = scene.add_skinned_mesh(strip(skeleton));
    (scene, [body, armature, skinned])
}

fn node<'a>(asset: &'a GltfAsset, name: &str) -> &'a crate::assets::ImportedNode {
    asset
        .nodes
        .iter()
        .find(|n| n.name == name)
        .unwrap_or_else(|| panic!("node '{name}' exists"))
}

/// Every `"key":[..]` number array in exported JSON, for properties the loader would repair.
fn json_arrays(json: &str, key: &str) -> Vec<Vec<f32>> {
    json.split(&format!("\"{key}\":["))
        .skip(1)
        .map(|rest| {
            let end = rest.find(']').expect("array closes");
            rest[..end]
                .split(',')
                .map(|v| v.parse().expect("number"))
                .collect()
        })
        .collect()
}

#[test]
fn nodes_exported_only_as_joints_do_not_bring_their_meshes_into_a_subtree_export() {
    let (scene, [_, _, skinned]) = character();
    let exporter = GltfExporter::new().with_root(skinned);
    let asset = parse_glb(&exporter.write_glb(&scene)).expect("glb");
    // The joints and their ancestors are needed for the skin, their meshes were not asked for.
    assert_eq!(
        node_names(&asset),
        ["strip", "body", "armature", "lower", "upper"]
    );
    assert_eq!(asset.meshes.len(), 1, "only the strip");
    for name in ["body", "armature", "lower", "upper"] {
        assert_eq!(node(&asset, name).mesh, None, "{name}");
    }
    assert_eq!(asset.skins[0].joints, [3, 4]);
}

#[test]
fn joint_only_nodes_leave_their_skinned_meshes_and_lods_behind_too() {
    // `armature` is a LOD and `lower` carries a second skinned mesh; `strip` needs both only as
    // ancestors and joints.
    let mut scene = Scene::new();
    let armature = scene.add_lod(
        Lod::new(StandardMaterial::ceramic())
            .with_name("armature")
            .with_level(0.0, SphereGeometry::new(1.0, 8)),
    );
    let far = scene.add_group("far", Transform::from_xyz(5.0, 0.0, 0.0));
    let world = scene.graph().world_matrices();
    let inner = Skeleton::from_bind_world_matrices(vec![far], &world);
    // The strip comes first in the scene's list of skinned meshes, so `lower` is already pulled
    // in as its joint by the time `lower`'s own mesh is looked at.
    let skinned = scene.add_skinned_mesh(strip_on(inner.clone()));
    let lower = scene.add_skinned_mesh_to(armature, strip_on(inner).with_name("lower"));
    let world = scene.graph().world_matrices();
    scene.skinned_mesh_mut(skinned).expect("strip").skeleton =
        Skeleton::from_bind_world_matrices(vec![lower], &world);

    let exporter = GltfExporter::new().with_root(skinned);
    let asset = parse_glb(&exporter.write_glb(&scene)).expect("glb");
    // `far` is a joint of `lower`'s own mesh only, which is not exported, so it stays out.
    assert_eq!(node_names(&asset), ["strip", "armature", "lower"]);
    assert_eq!(asset.meshes.len(), 1, "only the strip");
    assert_eq!(node(&asset, "armature").mesh, None);
    assert_eq!(node(&asset, "lower").mesh, None);
    assert_eq!(asset.skins.len(), 1);
}

#[test]
fn a_selected_root_below_a_joint_ancestor_does_not_confuse_the_common_root_check() {
    // root -> [hips -> spine, ik]: one skeleton under one parent. Selecting `hips` puts it ahead
    // of `root` in the file's node order, since `root` is only pulled in afterwards for `ik`.
    let mut scene = Scene::new();
    let root = scene.add_group("root", Transform::IDENTITY);
    let hips = scene.add_group_to(root, "hips", Transform::from_xyz(0.0, 1.0, 0.0));
    let spine = scene.add_group_to(hips, "spine", Transform::from_xyz(0.0, 0.5, 0.0));
    let ik = scene.add_group_to(root, "ik", Transform::from_xyz(1.0, 0.0, 0.0));
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(vec![hips, spine, ik], &world);
    let body = scene.add_skinned_mesh(strip(skeleton));

    let exporter = GltfExporter::new().with_roots([body, hips]);
    let asset = parse_glb(&exporter.write_glb(&scene)).expect("glb");
    assert!(asset.nodes.iter().all(|n| n.name != "skeleton_root"));
    let tops: Vec<&str> = asset.scenes[0]
        .nodes
        .iter()
        .map(|&n| asset.nodes[n].name.as_str())
        .collect();
    assert_eq!(tops, ["strip", "root"]);
}

#[test]
fn a_split_skeleton_is_detected_when_a_selected_root_precedes_its_parent() {
    // Skin one spans top-level `a` and `x` under top-level `p`; skin two pulls `p` in for `q`
    // after `x` was selected, so `x` precedes its parent in the file's node order.
    let mut scene = Scene::new();
    let a = scene.add_group("a", Transform::from_xyz(-1.0, 0.0, 0.0));
    let p = scene.add_group("p", Transform::from_xyz(1.0, 0.0, 0.0));
    let x = scene.add_group_to(p, "x", Transform::from_xyz(0.0, 1.0, 0.0));
    let q = scene.add_group_to(p, "q", Transform::from_xyz(0.0, 2.0, 0.0));
    let world = scene.graph().world_matrices();
    let first = scene.add_skinned_mesh(
        strip(Skeleton::from_bind_world_matrices(vec![a, x], &world)).with_name("first"),
    );
    let second = scene.add_skinned_mesh(
        strip_on(Skeleton::from_bind_world_matrices(vec![q], &world)).with_name("second"),
    );

    let exporter = GltfExporter::new().with_roots([a, x, first, second]);
    let asset = parse_glb(&exporter.write_glb(&scene)).expect("glb");
    let [root] = asset.scenes[0].nodes[..] else {
        panic!("one scene root expected, got {:?}", asset.scenes[0].nodes);
    };
    assert_eq!(asset.nodes[root].name, "skeleton_root");
}

#[test]
fn hidden_joints_are_exported_without_the_meshes_they_hide() {
    let (mut scene, [_, armature, _]) = character();
    scene.set_visible(armature, false);
    let asset = round_trip(&scene);
    // glTF has no visibility flag: a mesh written for hidden `upper` would show in other viewers.
    assert_eq!(node(&asset, "upper").mesh, None);
    assert!(node(&asset, "body").mesh.is_some(), "visible and selected");
    assert_eq!(asset.meshes.len(), 2, "body and strip");
    assert_eq!(asset.skins.len(), 1, "the skin still has its joints");
}

#[test]
fn a_skeleton_without_a_common_parent_gets_one_added_root() {
    let mut scene = Scene::new();
    let left = scene.add_group("left", Transform::from_xyz(-1.0, 0.0, 0.0));
    let tip = scene.add_group_to(left, "tip", Transform::from_xyz(0.0, 1.0, 0.0));
    let right = scene.add_group("right", Transform::from_xyz(1.0, 0.0, 0.0));
    let world = scene.graph().world_matrices();
    // The first two joints share `left`; only the third lies under another root.
    let skeleton = Skeleton::from_bind_world_matrices(vec![left, tip, right], &world);
    let skinned = scene.add_skinned_mesh(strip(skeleton));
    scene.transform_mut(right).expect("right").position.y = 2.0;

    let asset = round_trip(&scene);
    // glTF requires the joints of a skin to descend from one node.
    let [root] = asset.scenes[0].nodes[..] else {
        panic!("one scene root expected, got {:?}", asset.scenes[0].nodes);
    };
    assert_eq!(asset.nodes[root].name, "skeleton_root");
    assert_eq!(asset.nodes[root].transform, Transform::IDENTITY);
    let children: Vec<&str> = asset.nodes[root]
        .children
        .iter()
        .map(|&c| asset.nodes[c].name.as_str())
        .collect();
    assert_eq!(children, ["left", "right", "strip"]);

    // The added node changes no pose.
    let mut restored = Scene::new();
    let instance = asset.instantiate_animated_into(&mut restored, &mut AnimationMixer::new());
    assert_eq!(
        deformed(&restored, instance.skinned_nodes[0]),
        deformed(&scene, skinned)
    );
}

#[test]
fn a_skeleton_under_one_parent_keeps_the_scene_roots_as_they_are() {
    let rig = build_rig();
    let asset = round_trip(&rig.scene);
    assert!(asset.nodes.iter().all(|n| n.name != "skeleton_root"));
    assert_eq!(asset.scenes[0].nodes.len(), 3, "armature, strip, prop");
}

#[test]
fn a_mesh_using_index_65535_is_written_with_32_bit_indices() {
    // glTF reserves the largest value of an index type for primitive restart.
    let mesh_with = |vertex_count: usize| {
        let vertices = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [0.0; 2]); vertex_count];
        let last = (vertex_count - 1) as u16;
        Mesh::new(
            Geometry::custom(MeshData::new(vertices, vec![0, 1, last])),
            StandardMaterial::gold(),
        )
    };
    let export = |vertex_count: usize| {
        let mut scene = Scene::new();
        scene.add_mesh(mesh_with(vertex_count));
        GltfExporter::new().write_gltf(&scene)
    };
    let (short, wide) = ("\"componentType\":5123", "\"componentType\":5125");

    let at_limit = export(65_535);
    assert!(at_limit.contains(short) && !at_limit.contains(wide));
    let over = export(65_536);
    assert!(over.contains(wide) && !over.contains(short));
    let asset = parse_gltf(&over).expect("wide indices load");
    let triangles: usize = asset.meshes[0]
        .primitives
        .iter()
        .map(|p| p.mesh.indices.len() / 3)
        .sum();
    assert_eq!(triangles, 1);
}

#[test]
fn rotations_are_written_as_unit_quaternions() {
    let turn = Quat::from_rotation_y(0.5);
    let mut scene = Scene::new();
    let scaled = scene.add_group("scaled", Transform::IDENTITY);
    let zero = scene.add_group("zero", Transform::IDENTITY);
    scene.transform_mut(scaled).expect("scaled").rotation = turn * 3.0;
    scene.transform_mut(zero).expect("zero").rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    // A rotation that is already unit must come through bit for bit.
    let quarter = Quat::from_rotation_x(FRAC_PI_2);
    scene.add_group("exact", Transform::IDENTITY.with_rotation(quarter));
    let clip = AnimationClip::new(
        "spin",
        vec![
            KeyframeTrack::rotation(
                scaled,
                vec![0.0, 1.0],
                vec![turn * 0.25, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)],
            ),
            KeyframeTrack::rotation_cubic(
                zero,
                vec![0.0],
                vec![[turn * 5.0, turn * 2.0, turn * 7.0]],
            ),
        ],
    );
    let exporter = GltfExporter::new().with_clip(&clip);

    // Read from the JSON itself: the loader would normalize a rotation on the way back in.
    let rotations: Vec<Quat> = json_arrays(&exporter.write_gltf(&scene), "rotation")
        .iter()
        .map(|q| Quat::from_slice(q))
        .collect();
    assert!(rotations.iter().any(|q| q.abs_diff_eq(turn, 1e-6)));
    assert!(rotations.contains(&quarter), "{rotations:?}");
    assert!(
        rotations.iter().all(|q| (q.length() - 1.0).abs() < 1e-6),
        "{rotations:?}"
    );

    let asset = parse_glb(&exporter.write_glb(&scene)).expect("glb");
    let [linear, cubic] = &asset.animations[0].channels[..] else {
        panic!("two channels expected");
    };
    let quats = |values: &[f32]| -> Vec<Quat> {
        values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&q| Quat::from_array(q))
            .collect()
    };
    let keys = quats(&linear.values);
    assert!(keys[0].abs_diff_eq(turn, 1e-6));
    assert_eq!(keys[1], Quat::IDENTITY, "a zero rotation has no direction");
    // Cubic keys are in-tangent, value, out-tangent: tangents are not rotations and stay as given.
    let spline = quats(&cubic.values);
    assert_eq!(spline[0], turn * 5.0);
    assert!(spline[1].abs_diff_eq(turn, 1e-6));
    assert_eq!(spline[2], turn * 7.0);
}

#[test]
fn tracks_with_key_times_gltf_forbids_and_repeated_targets_are_skipped() {
    let rig = build_rig();
    let [lower, upper] = rig.bones;
    let pair = vec![Vec3::ZERO, Vec3::Y];
    let clip = AnimationClip::new(
        "times",
        vec![
            KeyframeTrack::translation(lower, vec![0.0, 1.0], pair.clone()),
            // A second translation of `lower`: glTF allows one channel per node property.
            KeyframeTrack::translation(lower, vec![0.0, 2.0], vec![Vec3::X, Vec3::Z]),
            // Out of order, repeated, negative, and non-finite key times.
            KeyframeTrack::translation(upper, vec![1.0, 0.5], pair.clone()),
            KeyframeTrack::scale(lower, vec![0.0, 0.0], pair.clone()),
            KeyframeTrack::scale(upper, vec![-1.0, 0.0], pair.clone()),
            KeyframeTrack::translation(rig.prop, vec![0.0, f32::NAN], pair.clone()),
            KeyframeTrack::scale(rig.prop, vec![0.0, f32::INFINITY], pair.clone()),
        ],
    );
    let exporter = GltfExporter::new().with_clip(&clip);
    let asset = parse_glb(&exporter.write_glb(&rig.scene)).expect("glb");
    let [channel] = &asset.animations[0].channels[..] else {
        panic!(
            "one channel expected, got {}",
            asset.animations[0].channels.len()
        );
    };
    assert_eq!(asset.nodes[channel.target_node].name, "lower");
    assert_eq!(channel.property, ImportedChannelProperty::Translation);
    assert_eq!(channel.times, [0.0, 1.0]);
    assert_eq!(
        channel.values,
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "the first track wins"
    );
}

#[test]
fn a_skeleton_listing_a_joint_twice_falls_back_to_the_bind_pose_mesh() {
    let mut scene = Scene::new();
    let bone = scene.add_group("bone", Transform::IDENTITY);
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(vec![bone, bone], &world);
    scene.add_skinned_mesh(strip(skeleton));
    let asset = round_trip(&scene);
    // glTF requires the joints of a skin to be unique.
    assert!(asset.skins.is_empty());
    let strip = node(&asset, "strip");
    assert_eq!(strip.skin, None);
    let primitive = &asset.meshes[strip.mesh.expect("mesh")].primitives[0];
    assert!(primitive.skin_joints.is_empty());
    assert_eq!(primitive.mesh.indices.len(), 6);
}

#[test]
fn triangles_that_gltf_cannot_hold_are_left_out_of_a_mesh() {
    let vertices = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [0.0; 2]); 4];
    // Triangle two indexes past the four vertices, and a stray index follows the last triangle.
    let indices = vec![0, 1, 2, 2, 3, 9, 0, 2, 3, 1];
    let mut scene = Scene::new();
    scene.add_mesh(
        Mesh::new(
            Geometry::custom(MeshData::new(vertices.clone(), indices)),
            StandardMaterial::gold(),
        )
        .with_name("patched"),
    );
    scene.add_mesh(
        Mesh::new(
            Geometry::custom(MeshData::new(vertices.clone(), vec![0, 1, 2, 3])),
            StandardMaterial::copper(),
        )
        .with_name("stray_only"),
    );
    scene.add_mesh(
        Mesh::new(
            Geometry::custom(MeshData::new(vertices, vec![0, 1, 4])),
            StandardMaterial::gold(),
        )
        .with_name("nothing_left"),
    );
    let asset = round_trip(&scene);
    let patched = node(&asset, "patched").mesh.expect("mesh");
    assert_eq!(
        asset.meshes[patched].primitives[0].mesh.indices,
        [0, 1, 2, 0, 2, 3]
    );
    let stray_only = node(&asset, "stray_only").mesh.expect("mesh");
    assert_eq!(
        asset.meshes[stray_only].primitives[0].mesh.indices,
        [0, 1, 2]
    );
    assert_eq!(node(&asset, "nothing_left").mesh, None);
    assert_eq!(asset.meshes.len(), 2);
}

#[test]
fn joint_slots_past_the_skeleton_are_folded_onto_its_first_joint() {
    let rig = build_rig();
    let mut scene = rig.scene;
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(rig.bones.to_vec(), &world);
    let mut loose = strip(skeleton).with_name("loose");
    loose.joints = vec![[7u16, 1, 0, 0]; 4].into();
    scene.add_skinned_mesh(loose);
    let asset = round_trip(&scene);
    let mesh = node(&asset, "loose").mesh.expect("mesh");
    // A joint index past the skin's two joints would make the file invalid.
    assert_eq!(
        asset.meshes[mesh].primitives[0].skin_joints,
        [[0u16, 1, 0, 0]; 4]
    );
}

#[test]
fn morph_targets_shorter_than_their_mesh_are_padded_with_zero_deltas() {
    let mut scene = Scene::new();
    scene.add_mesh(cube("short").with_morph_targets(
        vec![
            MorphTarget::new("partial", vec![[0.0, 1.0, 0.0]; 3]).with_normal_deltas(vec![
                [
                    1.0, 0.0, 0.0
                ];
                2
            ]),
        ],
        vec![1.0],
    ));
    let asset = round_trip(&scene);
    // glTF needs one delta per vertex in every target.
    let target = &asset.meshes[0].primitives[0].morph_targets[0];
    assert_eq!(target.position_deltas.len(), 24);
    assert_eq!(target.position_deltas[2], [0.0, 1.0, 0.0]);
    assert_eq!(target.position_deltas[3], [0.0; 3]);
    assert_eq!(target.normal_deltas.len(), 24);
    assert_eq!(target.normal_deltas[2], [0.0; 3]);
}

#[test]
fn skinned_meshes_sharing_a_skeleton_share_one_skin() {
    let rig = build_rig();
    let mut scene = rig.scene;
    let world = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(rig.bones.to_vec(), &world);
    scene.add_skinned_mesh(strip(skeleton.clone()).with_name("first"));
    scene.add_skinned_mesh(strip(skeleton).with_name("second"));
    let asset = round_trip(&scene);
    assert_eq!(
        node(&asset, "first").skin,
        node(&asset, "second").skin,
        "one skeleton, one skin"
    );
    assert!(node(&asset, "first").skin.is_some());
}

#[test]
fn lightmap_uvs_that_do_not_match_the_vertices_are_left_out() {
    // The field is public, so a mesh can hold a set `with_lightmap_uvs` would have dropped.
    let mut short = plane_mesh(1.0, 1.0);
    short.lightmap_uvs = vec![[0.5, 0.5]; 3];
    let mut scene = Scene::new();
    scene.add_mesh(Mesh::new(Geometry::custom(short), StandardMaterial::gold()).with_name("short"));

    // glTF requires every attribute of a primitive to have the count of its POSITION.
    assert!(
        !GltfExporter::new()
            .write_gltf(&scene)
            .contains("TEXCOORD_1")
    );
    let asset = round_trip(&scene);
    let mesh = node(&asset, "short").mesh.expect("mesh");
    let primitive = &asset.meshes[mesh].primitives[0];
    assert_eq!(primitive.mesh.vertices.len(), 4);
    assert!(primitive.mesh.lightmap_uvs.is_empty());
}
