use glam::{Mat4, Vec3};

use super::*;
use crate::camera::{Camera, Ray};
use crate::math::hash;
use crate::world::Scene;

const BOX: Geometry = Geometry::Box(Vec3::ONE);
const BALL: Geometry = Geometry::Sphere {
    radius: 0.5,
    segments: 16,
};

fn post() -> Geometry {
    Geometry::Cylinder {
        radius_top: 0.25,
        radius_bottom: 0.25,
        height: 3.0,
        radial_segments: 12,
        open_ended: false,
    }
}

fn at(x: f32, y: f32, z: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, y, z))
}

/// What the batch says about every instance, in id order.
fn snapshot(batch: &BatchedMesh) -> Vec<(u32, Mat4, [f32; 3])> {
    (0..batch.instance_count())
        .map(|i| {
            (
                batch.geometry_id_at(i).expect("geometry"),
                batch.matrix_at(i).expect("matrix"),
                batch.color_at(i).expect("color"),
            )
        })
        .collect()
}

/// Every instance is held by exactly one geometry, the one it names, at a place that has its
/// matrix.
fn assert_consistent(batch: &BatchedMesh) {
    let mut seen = vec![false; batch.instance_count()];
    for geometry_id in 0..batch.geometry_count() as u32 {
        let part = batch.part(geometry_id).expect("part");
        let ids = batch.instance_ids(geometry_id);
        assert_eq!(part.instance_count(), ids.len());
        for (local, &id) in ids.iter().enumerate() {
            assert!(!std::mem::replace(&mut seen[id as usize], true));
            assert_eq!(batch.geometry_id_at(id as usize), Some(geometry_id));
            assert_eq!(
                batch.matrix_at(id as usize),
                part.matrices().get(local).copied()
            );
            assert_eq!(
                batch.color_at(id as usize),
                Some(part.colors().map_or([1.0; 3], |colors| colors[local]))
            );
        }
    }
    assert!(
        seen.iter().all(|s| *s),
        "an instance is held by no geometry"
    );
}

#[test]
fn instance_ids_stay_put_while_instances_change_geometry_and_count() {
    let mut batch = BatchedMesh::from_geometries([BOX, BALL, post()], StandardMaterial::default());
    assert_eq!(batch.add_instance(3, Mat4::IDENTITY), None);
    let mut expected = Vec::new();
    for i in 0..200_i32 {
        let geometry = (hash(i, 0) * 3.0) as u32 % 3;
        let matrix = at(i as f32, hash(i, 1), 0.0);
        assert_eq!(batch.add_instance(geometry, matrix), Some(i as u32));
        let tint = [hash(i, 2), 0.5, 1.0];
        if i % 3 == 0 {
            assert!(batch.set_color_at(i as usize, tint));
        }
        expected.push((geometry, matrix, if i % 3 == 0 { tint } else { [1.0; 3] }));
    }
    assert_eq!(snapshot(&batch), expected);
    assert_consistent(&batch);

    // Moving instances between geometries keeps every id, matrix and tint.
    for i in (0..200).step_by(7) {
        let to = (expected[i].0 + 1) % 3;
        assert!(batch.set_geometry_id_at(i, to));
        expected[i].0 = to;
    }
    assert!(!batch.set_geometry_id_at(0, 3));
    assert!(!batch.set_geometry_id_at(200, 0));
    assert_eq!(snapshot(&batch), expected);
    assert_consistent(&batch);

    // Shrinking drops the highest ids; growing adds instances of the first geometry.
    batch.set_instance_count(120);
    expected.truncate(120);
    assert_eq!(snapshot(&batch), expected);
    batch.set_instance_count(125);
    expected.resize(125, (0, Mat4::IDENTITY, [1.0; 3]));
    assert_eq!(snapshot(&batch), expected);
    assert_consistent(&batch);

    // A shorter geometry list sends the instances of dropped geometries to the first one.
    batch.set_geometries([BOX, BALL]);
    for slot in &mut expected {
        if slot.0 == 2 {
            slot.0 = 0;
        }
    }
    assert_eq!(snapshot(&batch), expected);
    assert_consistent(&batch);

    batch.set_geometries(Vec::<Geometry>::new());
    assert_eq!((batch.geometry_count(), batch.instance_count()), (0, 0));
    batch.set_instance_count(4);
    assert_eq!(batch.instance_count(), 0, "no geometry to draw");
}

#[test]
fn restating_a_batch_records_no_change() {
    let mut batch = BatchedMesh::from_geometries([BOX, BALL], StandardMaterial::default());
    let place = |batch: &mut BatchedMesh| {
        batch.set_geometries([BOX, BALL]);
        batch.set_instance_count(64);
        for i in 0..64 {
            assert!(batch.set_instance_at(i, (i % 2) as u32, at(i as f32 * 2.0, 0.0, 0.0)));
        }
    };
    let versions = |batch: &BatchedMesh| {
        [0, 1].map(|g| {
            let part = batch.part(g).expect("part");
            (part.version(), part.spatial_index().id())
        })
    };
    place(&mut batch);
    let before = versions(&batch);
    place(&mut batch);
    assert_eq!(versions(&batch), before);

    // Moving one instance touches only the geometry that draws it.
    assert!(batch.set_matrix_at(3, at(6.0, 1.0, 0.0)));
    let after = versions(&batch);
    assert_eq!(after[0], before[0]);
    assert!(after[1].0 > before[1].0);
    assert_eq!(after[1].1, before[1].1, "a moved instance keeps the index");
}

#[test]
fn scene_pick_names_the_instance_and_through_it_the_geometry() {
    let mut scene = Scene::new();
    let group = scene.add_group("yard", Transform::from_xyz(50.0, 0.0, 0.0));
    let mut batch = BatchedMesh::from_geometries([BOX, BALL, post()], StandardMaterial::default());
    for i in 0..300 {
        let (x, z) = ((i % 20) as f32 * 3.0, (i / 20) as f32 * 3.0);
        batch.add_instance((i % 3) as u32, at(x, 0.0, z));
    }
    let node = scene.add_batched_mesh_to(group, batch);
    let down = |x: f32, z: f32| Ray::new(Vec3::new(50.0 + x, 20.0, z), Vec3::NEG_Y);
    let pick = |scene: &Scene, instance: usize| {
        let (x, z) = ((instance % 20) as f32 * 3.0, (instance / 20) as f32 * 3.0);
        scene.pick(&down(x, z)).expect("hits an instance")
    };

    // Instances 45, 46 and 47 draw the box, the ball and the post: each is hit at its own top.
    for (instance, top) in [(45, 0.5), (46, 0.5), (47, 1.5)] {
        let hit = pick(&scene, instance);
        assert_eq!((hit.tag, hit.instance_id), (node, Some(instance as u32)));
        assert!((hit.distance - (20.0 - top)).abs() < 0.02, "{instance}");
        let batch = scene.batched_mesh(node).expect("batch");
        assert_eq!(batch.geometry_id_at(instance), Some(instance as u32 % 3));
    }
    // The ball is round: a ray through the corner of its bounds misses, where a box is hit.
    assert!(scene.pick(&down(3.0 + 0.45, 0.45)).is_none());
    assert!(scene.pick(&down(0.45, 0.45)).is_some());

    // The pick follows an instance that changes geometry, and reports the nearest of two
    // geometries along one ray.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    assert!(batch.set_geometry_id_at(45, 2));
    let above = batch
        .add_instance(1, at(15.0, 4.0, 6.0))
        .expect("geometry 1");
    let hit = pick(&scene, 45);
    assert_eq!(hit.instance_id, Some(above));
    assert!((hit.distance - 15.5).abs() < 0.02);
    scene
        .batched_mesh_mut(node)
        .expect("batch")
        .set_instance_count(above as usize);
    let hit = pick(&scene, 45);
    assert_eq!(hit.instance_id, Some(45));
    assert!((hit.distance - 18.5).abs() < 0.02);

    // Instances block the line of sight to a point behind them, unless the batch is unpickable.
    let camera = Camera::perspective(
        Vec3::new(53.0, 0.0, 30.0),
        Vec3::new(53.0, 0.0, 6.0),
        Vec3::Y,
        0.9,
        4.0 / 3.0,
        0.1,
        2000.0,
    );
    let occluded = |scene: &Scene| {
        scene
            .project_anchor(&camera, Vec3::new(53.0, 0.0, -3.0), 800.0, 600.0, None)
            .expect("in view")
            .occluded
    };
    assert!(occluded(&scene));
    scene.batched_mesh_mut(node).expect("batch").pickable = false;
    assert!(!occluded(&scene));
    assert!(scene.pick(&down(0.0, 0.0)).is_none());
}

#[test]
fn a_ray_tests_a_few_instances_of_each_geometry_not_all_of_them() {
    let mut batch = BatchedMesh::from_geometries([BOX, BALL], StandardMaterial::default());
    for i in 0..20_000_i32 {
        let x = (hash(i, 0) - 0.5) * 400.0;
        let z = (hash(i, 1) - 0.5) * 400.0;
        batch.add_instance((i % 2) as u32, at(x, 0.0, z));
    }
    let mut tested = 0;
    for geometry_id in 0..2 {
        let part = batch.part(geometry_id).expect("part");
        part.spatial_index().raycast(
            Vec3::new(3.0, 50.0, -7.0),
            Vec3::new(0.2, -1.0, 0.1).normalize(),
            f32::INFINITY,
            |_, _| {
                tested += 1;
                None
            },
        );
    }
    assert!(tested <= 400, "tested {tested} of 20000 instances");
}

#[test]
fn keyed_upsert_retains_the_batch_and_removal_detaches_it() {
    let mut scene = Scene::new();
    let material = StandardMaterial::default();
    let id = scene
        .upsert_batched_mesh("props", [BOX, BALL], material, 8)
        .id();
    let placed = at(3.0, 0.0, 0.0);
    let batch = scene.batched_mesh_mut(id).expect("batch");
    assert_eq!(snapshot(batch), vec![(0, Mat4::IDENTITY, [1.0; 3]); 8]);
    assert!(batch.set_instance_at(2, 1, placed));

    // Upserting the same batch again keeps the node and what was placed; growing does too.
    let mut node = scene.upsert_batched_mesh("props", [BOX, BALL], material, 12);
    assert_eq!(node.id(), id);
    let batch = node.batch().expect("batched");
    assert_eq!(batch.instance_count(), 12);
    assert_eq!(
        (batch.geometry_id_at(2), batch.matrix_at(2)),
        (Some(1), Some(placed))
    );
    let aabb = scene.node_world_aabb(id).expect("bounds");
    assert!((aabb.max.x - 3.5).abs() < 1e-5 && (aabb.min.x + 0.5).abs() < 1e-5);

    // A key that held something else is taken over.
    scene.upsert_instanced_mesh("props", BOX, material, 2);
    assert!(scene.batched_mesh(id).is_none() && scene.batched_meshes().is_empty());
    scene.upsert_batched_mesh("props", [BOX], material, 2);
    assert!(scene.instanced_mesh(id).is_none());

    // Removing the first of two attachments keeps the second reachable.
    let mut other = BatchedMesh::from_geometries([BALL], material);
    other.set_instance_count(3);
    let other = scene.add_batched_mesh(other);
    assert!(scene.remove_key("props"));
    assert!(scene.batched_mesh(id).is_none());
    assert_eq!(
        scene.batched_mesh(other).map(BatchedMesh::instance_count),
        Some(3)
    );
    scene.clear();
    assert!(scene.batched_meshes().is_empty());
}

#[test]
fn a_geometry_replaced_under_its_id_is_what_its_instances_draw_and_are_picked_as() {
    let mut scene = Scene::new();
    let mut batch = BatchedMesh::from_geometries([BOX, BALL], StandardMaterial::default());
    batch.add_instance(0, at(0.0, 0.0, 0.0));
    batch.add_instance(1, at(10.0, 0.0, 0.0));
    let node = scene.add_batched_mesh(batch);
    let down = |x: f32| Ray::new(Vec3::new(x, 20.0, 0.0), Vec3::NEG_Y);
    let top = |scene: &Scene, x: f32| {
        let hit = scene.pick(&down(x)).expect("hits an instance");
        (hit.instance_id, 20.0 - hit.distance)
    };
    let (instance, height) = top(&scene, 10.0);
    assert_eq!(instance, Some(1));
    assert!((height - 0.5).abs() < 0.02, "the ball is hit at its top");

    // The post takes the ball's id: instance 1 is where it was and is now a post.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    let before = snapshot(batch);
    batch.set_geometries([BOX, post()]);
    assert_eq!(batch.geometry(1), Some(&post()));
    assert_eq!(batch.geometry(0), Some(&BOX));
    assert_eq!(snapshot(batch), before);
    assert_consistent(batch);
    let (instance, height) = top(&scene, 10.0);
    assert_eq!(instance, Some(1));
    assert!((height - 1.5).abs() < 0.02, "the post is hit at its top");
    let (instance, height) = top(&scene, 0.0);
    assert_eq!(instance, Some(0));
    assert!((height - 0.5).abs() < 0.02, "the box is untouched");

    // Stating the list again records no change.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    let version = batch.part(1).expect("part").version();
    batch.set_geometries([BOX, post()]);
    assert_eq!(batch.part(1).expect("part").version(), version);
}
