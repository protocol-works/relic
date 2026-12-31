use glam::{Quat, Vec2, Vec3};

use super::*;
use crate::camera::PerspectiveCamera;
use crate::geometry::{
    BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, PlaneGeometry, SphereGeometry,
    TorusGeometry,
};
use crate::gizmo::{GizmoMode, TransformControls};
use crate::material::{
    DirectionalLight, PhysicalMaterial, PointLight, SpotLight, StandardMaterial,
};
use crate::scene::Transform;
use crate::world::{LineSegments, Mesh, Scene};

fn build_rich_test_scene() -> (Scene, Camera, NodeId, NodeId) {
    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.80, 0.38), 2.3)
                .with_color_hex(0xfff1dc)
                .with_cast_shadow(true),
        );
    scene.add_directional_light(
        DirectionalLight::new(Vec3::new(0.55, 0.45, -0.70), 0.65).with_color_hex(0x9dc4ff),
    );
    scene.add_point_light(
        PointLight::new(Vec3::new(2.2, 2.8, 1.4), 0xffb347, 4.5, 14.0).with_cast_shadow(true),
    );
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(-2.8, 4.2, 2.4),
            Vec3::new(0.0, 0.8, 0.0),
            0x7dd3fc,
            6.0,
            18.0,
            0.48,
        )
        .with_angles(0.26, 0.48)
        .with_cast_shadow(true),
    );

    let floor = scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(12.0, 8.0),
            StandardMaterial::obsidian().with_roughness(0.78),
        )
        .with_name("Floor")
        .with_pickable(false),
    );
    let _ = floor;

    let stage_group = scene.add_group(
        "Pedestal Assembly",
        Transform::from_xyz(-1.5, 0.25, 0.4)
            .with_rotation(Quat::from_rotation_y(0.35))
            .with_scale(Vec3::new(1.1, 1.0, 0.95)),
    );
    let _plinth = scene.add_mesh_to(
        stage_group,
        Mesh::new(
            BoxGeometry::new(1.4, 0.5, 1.4),
            StandardMaterial::ceramic().with_roughness(0.24),
        )
        .with_name("Marble Plinth"),
    );
    let column = scene.add_mesh_to(
        stage_group,
        Mesh::new(
            CylinderGeometry::new(0.38, 0.46, 1.1, 32),
            PhysicalMaterial::clearcoat_paint(0x1d4ed8, 0.28, 0.05),
        )
        .with_name("Cobalt Column")
        .with_xyz(0.0, 0.8, 0.0),
    );
    let hero_torus = scene.add_mesh_to(
        column,
        Mesh::new(
            TorusGeometry::new(0.56, 0.16, 24, 64),
            StandardMaterial::gold(),
        )
        .with_name("Solar Torus")
        .with_xyz(0.0, 0.95, 0.0)
        .with_rotation(Quat::from_rotation_x(0.42)),
    );
    let _orb = scene.add_mesh_to(
        hero_torus,
        Mesh::new(
            SphereGeometry::new(0.22, 28),
            StandardMaterial::emissive_hex(0xff9a28, 2.4),
        )
        .with_name("Core Sun"),
    );

    let _capsule = scene.add_mesh(
        Mesh::new(
            CapsuleGeometry::new(0.32, 0.75, 12, 28),
            StandardMaterial::glass(0x34d399, 0.62),
        )
        .with_name("Emerald Capsule")
        .with_xyz(1.8, 0.9, -0.3)
        .with_cast_shadow(false),
    );
    let hidden_cone = scene.add_mesh(
        Mesh::new(
            ConeGeometry::open(0.45, 1.2, 24),
            StandardMaterial::copper(),
        )
        .with_name("Hidden Spire")
        .with_transform(Transform::from_xyz(2.6, 0.6, 0.8).with_visible(false)),
    );
    let _ = hidden_cone;

    let camera = PerspectiveCamera::new(0.58, 16.0 / 9.0, 0.12, 120.0)
        .look_at(Vec3::new(0.4, 2.6, 7.2), Vec3::new(-0.2, 1.1, 0.0))
        .into_camera();

    (scene, camera, stage_group, hero_torus)
}

#[test]
fn relicscene_round_trip_preserves_hierarchy_primitives_materials_lights_camera_and_determinism() {
    let (mut scene, camera, stage_group, hero_torus) = build_rich_test_scene();

    // Attach internal TransformControls gizmo + debug helper line to confirm neither leaks into
    // the exported .relicscene document.
    let mut gizmo = TransformControls::new().with_mode(GizmoMode::Translate);
    gizmo.attach(hero_torus);
    let _ = gizmo.sync_to_scene(&mut scene, &camera);
    let _grid = scene.add_lines(LineSegments::grid(8.0, 8, 0x334155, 0.5));

    let doc1 = PrefabDocument::from_scene_with_camera(&scene, &camera).with_name("Atelier Test");
    assert_eq!(doc1.version, PREFAB_FORMAT_VERSION);
    assert_eq!(doc1.background_hex, 0x0b0e14);
    // Floor + Pedestal Assembly (group) + Plinth + Column + Torus + Core Sun + Capsule + Spire = 8.
    assert_eq!(doc1.nodes.len(), 8);
    // 2 directional + 1 point + 1 spot = 4 lights.
    assert_eq!(doc1.lights.len(), 4);
    assert!(doc1.camera.is_some());

    let json1 = doc1.to_json_string();
    assert!(json1.contains("\"format\": \"relicscene\""));
    assert!(!json1.contains("__relic_transform_gizmo"));

    let parsed = PrefabDocument::from_json_str(&json1).expect("valid .relicscene JSON");
    assert_eq!(parsed, doc1);

    let mut target = Scene::new();
    let inst = parsed.instantiate_into(&mut target);
    assert_eq!(inst.node_ids.len(), 8);
    assert_eq!(inst.root_nodes.len(), 4); // Floor, Pedestal Assembly, Capsule, Hidden Spire
    assert_eq!(target.meshes().len(), 7);
    assert_eq!(target.extra_directional_lights().len(), 1);
    assert_eq!(target.point_lights().len(), 1);
    assert_eq!(target.spot_lights().len(), 1);

    // 3-level nested world matrix of Solar Torus matches the source scene within float precision.
    let src_world = scene.world_matrix(hero_torus);
    let dst_torus = inst.node_ids[4];
    let dst_world = target.world_matrix(dst_torus);
    assert!(src_world.abs_diff_eq(dst_world, 1e-5));
    assert!(
        scene
            .world_matrix(stage_group)
            .abs_diff_eq(target.world_matrix(inst.node_ids[1]), 1e-5)
    );

    // Clearcoat, alpha transparency, emissive, non-pickable, and hidden flags all round-trip.
    let dst_col_mat = target.material(inst.node_ids[3]).expect("column material");
    assert!((dst_col_mat.clearcoat - 1.0).abs() < 1e-6);
    assert!((dst_col_mat.clearcoat_roughness - 0.05).abs() < 1e-6);

    let dst_cap_mat = target.material(inst.node_ids[6]).expect("capsule material");
    assert!(dst_cap_mat.is_transparent());
    assert!((dst_cap_mat.opacity - 0.62).abs() < 1e-6);
    assert!(!target.mesh(inst.node_ids[6]).expect("capsule").cast_shadow);
    assert!(!target.mesh(inst.node_ids[0]).expect("floor").pickable);
    assert!(!target.graph().world_visible(inst.node_ids[7]));

    let restored_cam = inst.camera.expect("restored perspective camera");
    assert!(
        restored_cam
            .view_proj()
            .abs_diff_eq(camera.view_proj(), 1e-5)
    );

    // Second export from the instantiated scene is byte-for-byte deterministic!
    let doc2 =
        PrefabDocument::from_scene_with_camera(&target, &restored_cam).with_name("Atelier Test");
    let json2 = doc2.to_json_string();
    assert_eq!(json1, json2);
}

#[test]
fn relicscene_parser_rejects_malformed_json_bad_versions_invalid_fields_and_cyclic_hierarchies() {
    // 1. Malformed JSON syntax & non-UTF8 bytes.
    assert!(matches!(
        PrefabDocument::from_bytes(&[0xff, 0xfe]),
        Err(PrefabError::MalformedJson { .. })
    ));
    for bad_json in [
        "",
        "{",
        r#"{"version": 1, "nodes": []"#,
        r#"{"version": 1, "nodes": []} trailing"#,
        "{\"version\": 1, \"name\": \"bad\nraw\", \"nodes\": []}",
        r#"{"version": 01, "nodes": []}"#,
    ] {
        assert!(
            matches!(
                PrefabDocument::from_json_str(bad_json),
                Err(PrefabError::MalformedJson { .. })
            ),
            "expected MalformedJson for {bad_json:?}"
        );
    }

    // 2. Unsupported format versions.
    assert_eq!(
        PrefabDocument::from_json_str(r#"{"version": 99, "nodes": []}"#),
        Err(PrefabError::UnsupportedVersion(99))
    );
    assert_eq!(
        PrefabDocument::from_json_str(r#"{"version": 0, "nodes": []}"#),
        Err(PrefabError::UnsupportedVersion(0))
    );

    // 3. Missing required fields.
    assert_eq!(
        PrefabDocument::from_json_str(r#"{"name": "NoVersion", "nodes": []}"#),
        Err(PrefabError::MissingField("version"))
    );
    assert_eq!(
        PrefabDocument::from_json_str(r#"{"version": 1, "name": "NoNodes"}"#),
        Err(PrefabError::MissingField("nodes"))
    );

    // 4. Invalid fields (wrong format tag, bad hex, unknown primitive/light kind, bad camera clip).
    for invalid in [
        r#"{"format": "gltf", "version": 1, "nodes": []}"#,
        r##"{"version": 1, "background_hex": "#12zz99", "nodes": []}"##,
        r#"{"version": 1, "lights": [{"kind": "laser", "color": [1,1,1], "intensity": 1}], "nodes": []}"#,
        r#"{"version": 1, "nodes": [{"name": "bad", "mesh": {"primitive": {"kind": "teapot"}}}]}"#,
        r#"{"version": 1, "nodes": [{"name": "zero_box", "mesh": {"primitive": {"kind": "box", "size": [1, 0, 1]}}}]}"#,
        r#"{"version": 1, "camera": {"eye": [0,0,5], "target": [0,0,0], "fov_y_rad": 0.6, "near": 10.0, "far": 2.0}, "nodes": []}"#,
    ] {
        assert!(
            matches!(
                PrefabDocument::from_json_str(invalid),
                Err(PrefabError::InvalidField { .. })
            ),
            "expected InvalidField for {invalid}"
        );
    }

    // 5. Invalid hierarchies: out-of-bounds parent, self-parent, 2-node cycle, and excessive depth.
    for bad_tree in [
        r#"{"version": 1, "nodes": [{"name": "orphan", "parent": 4}]}"#,
        r#"{"version": 1, "nodes": [{"name": "self", "parent": 0}]}"#,
        r#"{"version": 1, "nodes": [{"name": "a", "parent": 1}, {"name": "b", "parent": 0}]}"#,
    ] {
        assert!(
            matches!(
                PrefabDocument::from_json_str(bad_tree),
                Err(PrefabError::InvalidHierarchy(_))
            ),
            "expected InvalidHierarchy for {bad_tree}"
        );
    }

    let mut too_deep = PrefabDocument::new("Deep");
    for i in 0..=(MAX_PREFAB_DEPTH + 2) {
        let mut node = PrefabNode::group(format!("n{i}"), Transform::IDENTITY);
        if i > 0 {
            node = node.with_parent(i - 1);
        }
        too_deep.nodes.push(node);
    }
    assert!(matches!(
        too_deep.validate(),
        Err(PrefabError::InvalidHierarchy(_))
    ));

    // Non-topological parent > child order WITHOUT cycles is valid and instantiates cleanly!
    let reversed = PrefabDocument::from_json_str(
        r#"{
            "version": 1,
            "nodes": [
                {
                    "name": "Child",
                    "parent": 1,
                    "transform": {"position": [0, 2, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1], "visible": true},
                    "mesh": {"primitive": {"kind": "plane", "size": [2, 2]}}
                },
                {
                    "name": "Parent",
                    "parent": null,
                    "transform": {"position": [3, 1, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1], "visible": true},
                    "mesh": null
                }
            ]
        }"#,
    )
    .expect("acyclic forward parent reference parses");
    let mut rev_scene = Scene::new();
    let rev_inst = reversed.instantiate_into(&mut rev_scene);
    assert_eq!(rev_inst.node_ids.len(), 2);
    assert!(
        rev_scene
            .world_position(rev_inst.node_ids[0])
            .distance(Vec3::new(3.0, 3.0, 0.0))
            < 1e-5
    );
    let _ = Vec2::ONE;
}

#[test]
fn editor_history_executes_undos_redos_truncates_redo_branch_and_remaps_deleted_subtrees() {
    let mut scene = Scene::new();
    let root_group = scene.add_group("Hero Pedestal", Transform::from_xyz(1.0, 0.0, 0.0));
    let mesh_node = scene.add_mesh_to(
        root_group,
        Mesh::new(SphereGeometry::new(0.6, 24), StandardMaterial::gold())
            .with_name("Hero Orb")
            .with_xyz(0.0, 1.2, 0.0),
    );
    scene.set_outlined_nodes([mesh_node]);

    let initial_tf = scene.graph().node(mesh_node).expect("orb").transform;
    let initial_mat = *scene.material(mesh_node).expect("orb mat");

    let mut history = EditorHistory::with_max_entries(8);
    assert!(!history.can_undo() && !history.can_redo());

    // Step 1: SetTransform
    let moved_tf = initial_tf
        .with_xyz(0.0, 2.4, -0.5)
        .with_rotation(Quat::from_rotation_y(0.8));
    assert!(history.execute(
        &mut scene,
        EditorCommand::set_transform(mesh_node, initial_tf, moved_tf),
    ));

    // Step 2: SetMaterial
    let edited_mat = StandardMaterial::obsidian().with_roughness(0.32);
    assert!(history.execute(
        &mut scene,
        EditorCommand::set_material(mesh_node, initial_mat, edited_mat),
    ));

    // Step 3: SetVisibility
    assert!(history.execute(
        &mut scene,
        EditorCommand::set_visibility(mesh_node, true, false),
    ));
    assert!(!scene.graph().world_visible(mesh_node));
    assert!(history.execute(
        &mut scene,
        EditorCommand::set_visibility(mesh_node, false, true),
    ));

    // Step 4: DuplicateNode on the hierarchical group (clones both group + child orb!)
    assert!(history.execute(
        &mut scene,
        EditorCommand::duplicate_node(root_group, Vec3::new(2.5, 0.0, 0.0)),
    ));
    let dup_group = history.last_spawned_node().expect("duplicate spawned");
    assert_eq!(scene.meshes().len(), 2);
    assert!((scene.world_position(dup_group).x - 3.5).abs() < 1e-5);

    // Step 5: DeleteNode on the ORIGINAL hierarchical group!
    assert!(history.execute(&mut scene, EditorCommand::delete_node(root_group)));
    assert_eq!(scene.meshes().len(), 1);
    assert_eq!(history.undo_len(), 6);
    assert_eq!(history.redo_len(), 0);

    // Undo ALL 6 steps back to the exact initial scene state — note that undoing Step 5 respawns
    // `root_group` and `mesh_node` with bumped generational `NodeId`s, and `EditorHistory`
    // remaps Steps 1–4 automatically so they still undo cleanly!
    for step in (0..6).rev() {
        assert!(history.undo(&mut scene), "undo step {step} must succeed");
    }
    assert_eq!(history.undo_len(), 0);
    assert_eq!(history.redo_len(), 6);
    assert_eq!(scene.meshes().len(), 1);

    let restored_orb = scene.meshes()[0].node;
    assert_eq!(
        scene
            .graph()
            .node(restored_orb)
            .expect("restored")
            .transform,
        initial_tf
    );
    assert_eq!(*scene.material(restored_orb).expect("mat"), initial_mat);
    assert!(scene.graph().world_visible(restored_orb));
    assert!(scene.is_outlined(restored_orb));

    // Redo ALL 6 steps forward to the exact edited state!
    for step in 0..6 {
        assert!(history.redo(&mut scene), "redo step {step} must succeed");
    }
    assert_eq!(history.undo_len(), 6);
    assert_eq!(history.redo_len(), 0);
    assert_eq!(scene.meshes().len(), 1);

    // Undo twice (restoring deleted original + removing duplicate), then execute a new edit:
    // the 2 pending redo entries must be truncated!
    assert!(history.undo(&mut scene));
    assert!(history.undo(&mut scene));
    assert_eq!(history.redo_len(), 2);
    let live_orb = scene.meshes()[0].node;
    let cur_mat = *scene.material(live_orb).expect("mat");
    assert!(history.execute(
        &mut scene,
        EditorCommand::set_material(live_orb, cur_mat, StandardMaterial::copper()),
    ));
    assert_eq!(history.redo_len(), 0);
    assert!(!history.can_redo());

    // Bounded stack capacity eviction (`max_entries = 2`).
    let mut bounded = EditorHistory::with_max_entries(2);
    for i in 1..=4 {
        let prev = scene.graph().node(live_orb).expect("orb").transform;
        let next = prev.with_xyz(i as f32, 1.0, 0.0);
        assert!(bounded.execute(
            &mut scene,
            EditorCommand::set_transform(live_orb, prev, next)
        ));
    }
    assert_eq!(bounded.undo_len(), 2);
    assert_eq!(bounded.max_entries(), 2);
    bounded.clear();
    assert!(!bounded.can_undo() && !bounded.can_redo());
}
