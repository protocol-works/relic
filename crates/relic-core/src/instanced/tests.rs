use glam::{Mat4, Quat, Vec3};

use super::*;
use crate::camera::{Camera, Ray};
use crate::geometry::Geometry;
use crate::material::StandardMaterial;
use crate::math::hash;
use crate::raycast::raycast_aabb;
use crate::scene::Transform;
use crate::world::Scene;

const UNIT_BOX: Geometry = Geometry::Box(Vec3::ONE);

/// A deterministic scatter of unit boxes over a `span`-wide square on the ground.
fn scatter(count: usize, span: f32) -> InstancedMesh {
    InstancedMesh::from_transforms(
        UNIT_BOX,
        StandardMaterial::default(),
        (0..count as i32).map(|i| {
            Transform::from_xyz(
                (hash(i, 0) - 0.5) * span,
                hash(i, 1) * 2.0,
                (hash(i, 2) - 0.5) * span,
            )
            .with_rotation(Quat::from_rotation_y(hash(i, 3) * 6.0))
            .with_uniform_scale(0.5 + hash(i, 4))
        }),
    )
}

fn look(eye: Vec3, target: Vec3) -> Camera {
    Camera::perspective(eye, target, Vec3::Y, 0.9, 4.0 / 3.0, 0.1, 2000.0)
}

fn brute_force_bounds(mesh: &InstancedMesh, instance: usize) -> Aabb {
    transform_aabb(
        mesh.geometry().local_aabb().expect("box has bounds"),
        mesh.matrices()[instance],
    )
}

fn contains(outer: &Aabb, inner: &Aabb) -> bool {
    let eps = Vec3::splat(1e-4);
    (inner.min + eps).cmpge(outer.min).all() && (inner.max - eps).cmple(outer.max).all()
}

#[test]
fn every_instance_has_one_slot_inside_the_bounds_of_its_chunk() {
    let mesh = scatter(1000, 80.0);
    let bvh = mesh.spatial_index();
    let mut seen = vec![false; 1000];
    for chunk in 0..bvh.chunk_count() {
        let aabb = bvh.chunk_aabb(chunk).expect("chunk exists");
        for slot in bvh.chunk_slots(chunk) {
            let instance = bvh.order()[slot as usize] as usize;
            assert!(!seen[instance], "instance {instance} is in two slots");
            seen[instance] = true;
            assert_eq!(bvh.slot_of(instance), Some(slot));
            assert!(contains(&aabb, &brute_force_bounds(&mesh, instance)));
        }
    }
    assert!(seen.iter().all(|s| *s));
    let root = mesh.local_aabb().expect("non-empty");
    assert!((0..1000).all(|i| contains(&root, &brute_force_bounds(&mesh, i))));
    // Neighbours along the curve share a chunk, so a chunk spans far less than the scatter.
    let chunk_span = bvh
        .chunk_aabb(0)
        .expect("chunk exists")
        .size()
        .max_element();
    assert!(
        chunk_span < 40.0,
        "chunk spans {chunk_span} of an 80-wide field"
    );
}

#[test]
fn an_empty_mesh_has_no_bounds_and_nothing_to_hit_or_see() {
    let mesh = InstancedMesh::new(UNIT_BOX, StandardMaterial::default(), 0);
    let bvh = mesh.spatial_index();
    assert_eq!(bvh.chunk_count(), 0);
    assert_eq!(mesh.local_aabb(), None);
    assert_eq!(
        bvh.raycast(Vec3::ZERO, Vec3::X, f32::INFINITY, |_, _| Some(1.0)),
        None
    );
    let mut ranges = Vec::new();
    let frustum = Frustum::from_camera(&look(Vec3::Z, Vec3::ZERO));
    bvh.visible_slots(&frustum, Mat4::IDENTITY, &mut ranges);
    assert!(ranges.is_empty());
}

#[test]
fn raycast_agrees_with_testing_every_instance_and_tests_only_a_few() {
    let mesh = scatter(20_000, 400.0);
    let bvh = mesh.spatial_index();
    let mut hits = 0;
    for r in 0..200 {
        let origin = Vec3::new(
            (hash(r, 10) - 0.5) * 300.0,
            30.0 + hash(r, 11) * 20.0,
            (hash(r, 12) - 0.5) * 300.0,
        );
        let target = Vec3::new(
            (hash(r, 13) - 0.5) * 300.0,
            0.5,
            (hash(r, 14) - 0.5) * 300.0,
        );
        let ray = Ray::new(origin, (target - origin).normalize());
        let test = |instance: u32| {
            raycast_aabb(&ray, &brute_force_bounds(&mesh, instance as usize)).map(|h| h.t)
        };
        let expected = (0..20_000_u32)
            .filter_map(|i| test(i).map(|t| (i, t)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let mut tested = 0;
        let found = bvh.raycast(ray.origin, ray.dir, f32::INFINITY, |i, _| {
            tested += 1;
            test(i)
        });
        assert_eq!(found.map(|f| f.0), expected.map(|e| e.0), "ray {r}");
        assert!(tested <= 20_000 / 20, "ray {r} tested {tested} instances");
        hits += usize::from(found.is_some());
    }
    assert!(hits > 20, "only {hits} of 200 rays hit anything");
}

#[test]
fn visible_slots_keep_every_instance_the_frustum_touches_and_drop_far_chunks() {
    let mesh = scatter(5000, 300.0);
    let bvh = mesh.spatial_index();
    let camera = look(Vec3::new(0.0, 4.0, 0.0), Vec3::new(40.0, 0.0, 10.0));
    let frustum = Frustum::from_camera(&camera);
    let world = Mat4::from_translation(Vec3::new(5.0, 0.0, -3.0));
    let mut ranges = Vec::new();
    bvh.visible_slots(&frustum, world, &mut ranges);

    assert!(ranges.windows(2).all(|w| w[0].end < w[1].start));
    let kept: usize = ranges.iter().map(|r| r.len()).sum();
    assert!(kept > 0 && kept < 5000 / 2, "kept {kept} of 5000");
    for instance in 0..5000 {
        let aabb = transform_aabb(brute_force_bounds(&mesh, instance), world);
        if frustum.intersects_aabb(&aabb) {
            let slot = bvh.slot_of(instance).expect("slot");
            assert!(
                ranges.iter().any(|r| r.contains(&slot)),
                "visible instance {instance} was culled"
            );
        }
    }

    // A frustum that holds everything draws one range.
    let wide = look(Vec3::new(0.0, 900.0, 1.0), Vec3::ZERO);
    ranges.clear();
    bvh.visible_slots(&Frustum::from_camera(&wide), world, &mut ranges);
    assert_eq!(ranges, vec![0..5000]);
}

#[test]
fn a_moved_instance_keeps_the_index_and_marks_only_its_chunk() {
    let mut mesh = scatter(1000, 80.0);
    let id = mesh.spatial_index().id();
    let version = mesh.version();

    // Re-stating the same matrix or tint records nothing.
    assert!(mesh.set_matrix_at(7, mesh.matrices()[7]));
    assert!(mesh.set_color_at(7, [1.0; 3]));
    assert_eq!(mesh.version(), version);
    assert_eq!(mesh.colors(), None);

    let moved = Mat4::from_translation(Vec3::new(500.0, 0.0, 0.0));
    assert!(mesh.set_matrix_at(7, moved));
    assert!(mesh.set_color_at(900, [1.0, 0.0, 0.0]));
    assert!(!mesh.set_matrix_at(1000, moved));
    assert!(!mesh.set_color_at(1000, [0.0; 3]));
    assert_eq!(mesh.color_at(900), Some([1.0, 0.0, 0.0]));
    assert_eq!(mesh.color_at(3), Some([1.0; 3]));

    let bvh = mesh.spatial_index();
    assert_eq!(bvh.id(), id, "one write must not rebuild the index");
    let moved_chunk = bvh.slot_of(7).expect("slot") as usize / InstanceBvh::CHUNK;
    let tinted_chunk = bvh.slot_of(900).expect("slot") as usize / InstanceBvh::CHUNK;
    let stale: Vec<usize> = (0..bvh.chunk_count())
        .filter(|c| bvh.chunk_version(*c) > version)
        .collect();
    let mut expected = vec![moved_chunk, tinted_chunk];
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(stale, expected);
    // The bounds follow the instance to its new place.
    assert!(mesh.local_aabb().expect("bounds").max.x > 499.0);
    let hit = bvh.raycast(
        Vec3::new(500.0, 50.0, 0.0),
        Vec3::NEG_Y,
        f32::INFINITY,
        |i, _| (i == 7).then_some(49.5),
    );
    assert_eq!(hit, Some((7, 49.5)));
}

#[test]
fn bounds_shrink_back_when_a_moved_instance_returns() {
    // Five chunks: the tree has levels of 5, 3, 2 and 1 nodes, and the last chunk has no
    // sibling on any of them.
    let mut mesh = scatter(130, 20.0);
    let last = *mesh.spatial_index().order().last().expect("instances") as usize;
    let home = mesh.matrices()[last];
    let before = mesh.local_aabb().expect("bounds");
    let id = mesh.spatial_index().id();
    assert_eq!(mesh.spatial_index().chunk_count(), 5);

    mesh.set_matrix_at(last, Mat4::from_translation(Vec3::new(500.0, 0.0, 0.0)));
    assert!(mesh.local_aabb().expect("bounds").max.x > 499.0);
    mesh.set_matrix_at(last, home);

    // The same index, refitted: a stray instance must not leave shadow and culling bounds
    // inflated after it comes back.
    let bvh = mesh.spatial_index();
    assert_eq!(bvh.id(), id);
    assert_eq!(bvh.root_aabb(), Some(before));
    for chunk in 0..bvh.chunk_count() {
        let exact = bvh
            .chunk_slots(chunk)
            .map(|slot| brute_force_bounds(&mesh, bvh.order()[slot as usize] as usize))
            .reduce(union);
        assert_eq!(bvh.chunk_aabb(chunk), exact, "chunk {chunk}");
    }
}

#[test]
fn a_rebuilt_index_matches_one_built_from_scratch() {
    let mut mesh = scatter(500, 60.0);
    mesh.spatial_index();
    // Stamp a chunk of the index that is about to be dropped.
    mesh.set_matrix_at(0, Mat4::from_translation(Vec3::Y));
    let stamped = mesh.spatial_index().slot_of(0).expect("slot") as usize / InstanceBvh::CHUNK;
    assert!(mesh.spatial_index().chunk_version(stamped) > 0);
    // Fewer instances than the dropped index held: nothing of it may leak into the new one.
    mesh.set_instance_count(130);
    mesh.update_matrices(|i, m| *m = Mat4::from_translation(Vec3::X * i as f32) * *m);

    let rebuilt = mesh.spatial_index();
    let fresh = InstanceBvh::build(
        mesh.geometry().local_aabb().expect("box has bounds"),
        mesh.matrices(),
    );
    assert_eq!(rebuilt.order(), fresh.order());
    assert_eq!(rebuilt.chunk_count(), fresh.chunk_count());
    assert_eq!(rebuilt.root_aabb(), fresh.root_aabb());
    for chunk in 0..fresh.chunk_count() {
        assert_eq!(rebuilt.chunk_aabb(chunk), fresh.chunk_aabb(chunk));
        assert_eq!(rebuilt.chunk_version(chunk), 0);
    }
}

#[test]
fn node_setters_reach_the_instanced_mesh() {
    let mut scene = Scene::new();
    let id = scene
        .upsert_instanced_mesh("props", UNIT_BOX, StandardMaterial::default(), 4)
        .set_pickable(false)
        .set_cast_shadow(false)
        .set_receive_shadow(false)
        .set_frustum_culled(false)
        .set_double_sided(true)
        .set_geometry(Geometry::Sphere {
            radius: 1.0,
            segments: 8,
        })
        .id();
    let mesh = scene.instanced_mesh(id).expect("instanced mesh");
    assert!(!mesh.pickable && !mesh.cast_shadow && !mesh.receive_shadow && !mesh.frustum_culled);
    assert!(mesh.material.double_sided);
    assert!(matches!(mesh.geometry(), Geometry::Sphere { .. }));

    // A hidden-from-picking scatter must not swallow clicks meant for what is behind it.
    let down = Ray::new(Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y);
    assert!(scene.pick(&down).is_none());

    scene
        .node_mut("props")
        .expect("node")
        .set_material(StandardMaterial::gold());
    let gold = StandardMaterial::gold();
    assert_eq!(scene.instanced_mesh(id).map(|m| m.material), Some(gold));
    scene.material_mut(id).expect("material").roughness = 0.9;
    assert_eq!(
        scene.instanced_mesh(id).map(|m| m.material.roughness),
        Some(0.9)
    );
}

#[test]
fn rewriting_as_many_instances_as_there_are_rebuilds_a_tight_index() {
    let mut mesh = scatter(256, 40.0);
    let first = mesh.spatial_index().id();
    for i in 0..256 {
        mesh.set_matrix_at(
            i,
            Mat4::from_translation(Vec3::new(1000.0 + i as f32, 0.0, 0.0)),
        );
    }
    let bvh = mesh.spatial_index();
    assert_ne!(bvh.id(), first);
    assert!(bvh.root_aabb().expect("bounds").min.x > 900.0);

    let second = bvh.id();
    mesh.update_matrices(|_, m| *m = Mat4::from_translation(Vec3::Y) * *m);
    assert_ne!(mesh.spatial_index().id(), second);
    mesh.set_instance_count(300);
    assert_eq!(mesh.spatial_index().order().len(), 300);
    assert_eq!(mesh.matrix_at(299), Some(Mat4::IDENTITY));
}

#[test]
fn a_clone_gets_its_own_index() {
    let mesh = scatter(64, 10.0);
    let id = mesh.spatial_index().id();
    assert_ne!(mesh.clone().spatial_index().id(), id);
}

#[test]
fn scene_pick_returns_the_node_and_the_instance_under_the_ray() {
    let mut scene = Scene::new();
    let group = scene.add_group("field", Transform::from_xyz(100.0, 0.0, 0.0));
    let mut mesh = InstancedMesh::new(UNIT_BOX, StandardMaterial::default(), 400);
    for i in 0..400 {
        let (x, z) = ((i % 20) as f32 * 3.0, (i / 20) as f32 * 3.0);
        mesh.set_transform_at(i, Transform::from_xyz(x, 0.0, z));
    }
    let node = scene.add_instanced_mesh_to(group, mesh);

    // Instance 45 sits at local (15, 0, 6), so at world (115, 0, 6).
    let ray = Ray::new(Vec3::new(115.0, 20.0, 6.0), Vec3::NEG_Y);
    let hit = scene.pick(&ray).expect("hits an instance");
    assert_eq!(hit.tag, node);
    assert_eq!(hit.instance_id, Some(45));
    assert!((hit.distance - 19.5).abs() < 1e-4);
    assert!((hit.normal - Vec3::Y).length() < 1e-4);

    // Between instances the ray reaches nothing.
    let gap = Ray::new(Vec3::new(116.5, 20.0, 6.0), Vec3::NEG_Y);
    assert!(scene.pick(&gap).is_none());

    // An ordinary mesh in front wins and reports no instance.
    let lid = scene.add_mesh(crate::world::Mesh::new(
        Geometry::Box(Vec3::new(4.0, 0.2, 4.0)),
        StandardMaterial::default(),
    ));
    scene.transform_mut(lid).expect("lid transform").position = Vec3::new(115.0, 5.0, 6.0);
    let hit = scene.pick(&ray).expect("hits the lid");
    assert_eq!((hit.tag, hit.instance_id), (lid, None));

    // The instance still blocks the line of sight to a point beneath it.
    let camera = look(Vec3::new(118.0, 0.0, 30.0), Vec3::new(118.0, 0.0, 6.0));
    let behind = scene
        .project_anchor(&camera, Vec3::new(118.0, 0.0, 0.0), 800.0, 600.0, None)
        .expect("in view");
    assert!(behind.occluded);

    scene.instanced_mesh_mut(node).expect("mesh").pickable = false;
    assert_eq!(scene.pick(&ray).map(|h| h.tag), Some(lid));
}

#[test]
fn non_analytic_geometry_is_picked_through_its_triangles() {
    let mut scene = Scene::new();
    let cylinder = Geometry::Cylinder {
        radius_top: 0.5,
        radius_bottom: 0.5,
        height: 2.0,
        radial_segments: 16,
        open_ended: false,
    };
    let mesh = InstancedMesh::from_transforms(
        cylinder,
        StandardMaterial::default(),
        (0..10).map(|i| Transform::from_xyz(i as f32 * 4.0, 0.0, 0.0)),
    );
    let node = scene.add_instanced_mesh(mesh);
    let hit = scene
        .pick(&Ray::new(Vec3::new(12.0, 0.2, 10.0), Vec3::NEG_Z))
        .expect("hits the fourth cylinder");
    assert_eq!((hit.tag, hit.instance_id), (node, Some(3)));
    assert!((hit.distance - 9.5).abs() < 0.02);
    // The box around a cylinder is not the cylinder: a ray past its corner misses.
    assert!(
        scene
            .pick(&Ray::new(
                Vec3::new(12.45, 0.2, 10.0),
                Vec3::new(0.0, 0.0, -1.0)
            ))
            .is_some()
    );
    let corner = Ray::new(Vec3::new(12.48, 5.0, 0.48), Vec3::NEG_Y);
    assert!(scene.pick(&corner).is_none());
}

#[test]
fn keyed_upsert_retains_instances_and_removal_detaches_them() {
    let mut scene = Scene::new();
    let id = scene
        .upsert_instanced_mesh("bolts", UNIT_BOX, StandardMaterial::default(), 8)
        .id();
    let placed = Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0));
    scene
        .node_mut("bolts")
        .expect("node")
        .instances()
        .expect("instanced")
        .set_matrix_at(2, placed);
    let version = scene.instanced_mesh(id).expect("mesh").version();

    // Upserting the same mesh again keeps the node, the instances and the version.
    let mut node = scene.upsert_instanced_mesh("bolts", UNIT_BOX, StandardMaterial::default(), 8);
    assert_eq!(node.id(), id);
    node.instances()
        .expect("instanced")
        .set_matrix_at(2, placed);
    let mesh = scene.instanced_mesh(id).expect("mesh");
    assert_eq!((mesh.version(), mesh.matrix_at(2)), (version, Some(placed)));

    // Growing keeps what was placed.
    scene.upsert_instanced_mesh("bolts", UNIT_BOX, StandardMaterial::default(), 12);
    let mesh = scene.instanced_mesh(id).expect("mesh");
    assert_eq!(
        (mesh.instance_count(), mesh.matrix_at(2)),
        (12, Some(placed))
    );
    let aabb = scene.node_world_aabb(id).expect("bounds");
    assert!((aabb.max.x - 3.5).abs() < 1e-5 && (aabb.min.x + 0.5).abs() < 1e-5);

    // Removing the first of two attachments keeps the second reachable.
    let other =
        scene.add_instanced_mesh(InstancedMesh::new(UNIT_BOX, StandardMaterial::default(), 3));
    assert!(scene.remove_key("bolts"));
    assert!(scene.instanced_mesh(id).is_none());
    assert_eq!(scene.instanced_meshes().len(), 1);
    assert_eq!(
        scene
            .instanced_mesh(other)
            .map(InstancedMesh::instance_count),
        Some(3)
    );
    scene.clear();
    assert!(scene.instanced_meshes().is_empty());
}

#[test]
fn refit_matrices_updates_chunk_aabbs_in_place_without_changing_id_or_order() {
    let mut mesh = scatter(200, 30.0);
    let initial_id = mesh.spatial_index().id();
    let initial_order = mesh.spatial_index().order().to_vec();

    // Animate every instance with a vertical lift without changing instance count.
    mesh.refit_matrices(|i, m| {
        m.w_axis.y += 5.0 + (i % 7) as f32;
    });
    let version = mesh.version();
    let bvh = mesh.spatial_index();
    assert_eq!(bvh.id(), initial_id, "in-place refit must preserve BVH id");
    assert_eq!(
        bvh.order(),
        initial_order.as_slice(),
        "in-place refit must preserve slot order"
    );

    // Every leaf chunk AABB and the root AABB must match exact brute-force bounds,
    // and every chunk must be stamped with the new version.
    let mut expected_root: Option<Aabb> = None;
    for chunk in 0..bvh.chunk_count() {
        assert_eq!(bvh.chunk_version(chunk), version, "chunk {chunk} stamped");
        let exact = bvh
            .chunk_slots(chunk)
            .map(|slot| brute_force_bounds(&mesh, bvh.order()[slot as usize] as usize))
            .reduce(union);
        assert_eq!(bvh.chunk_aabb(chunk), exact, "chunk {chunk} bounds");
        if let Some(c) = exact {
            expected_root = Some(match expected_root {
                Some(r) => union(r, c),
                None => c,
            });
        }
    }
    assert_eq!(bvh.root_aabb(), expected_root);

    // Direct InstanceBvh::refit_all rejects mismatched counts.
    let mut standalone = InstanceBvh::build(
        mesh.geometry().local_aabb().expect("box has bounds"),
        mesh.matrices(),
    );
    assert!(!standalone.refit_all(
        mesh.geometry().local_aabb().expect("box has bounds"),
        &mesh.matrices()[..10],
        99,
    ));
}

#[test]
fn the_bytes_of_an_index_count_the_buffer_its_keys_are_sorted_in() {
    let mesh = scatter(1000, 80.0);
    let mut bvh = InstanceBvh::build(UNIT_BOX.local_aabb().expect("box"), mesh.matrices());
    let scratch = std::mem::take(&mut bvh.keys_scratch);
    assert!(scratch.capacity() >= 1000, "the sort used it");
    let without = bvh.heap_bytes();
    bvh.keys_scratch = scratch;
    let bytes = bvh.keys_scratch.capacity() * size_of::<u64>();
    assert_eq!(bvh.heap_bytes(), without + bytes);
}
