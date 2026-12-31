//! Unit & integration tests for [`super::WorldPartition`] covering hysteresis, budget capping,
//! forward-cone priority ordering, HLOD round-trips, `100 km` `DVec3` floating-origin precision,
//! `.relicpack` bundle streaming, and bit-exact replay determinism.

use glam::{DVec3, Vec3};

use super::*;
use crate::{
    AssetBundle, BoxGeometry, BundleError, BundleWriter, Mesh, Scene, SphereGeometry,
    StandardMaterial, Transform, WorldOrigin,
};

#[test]
fn hysteresis_band_prevents_load_unload_and_hlod_thrashing_across_boundaries() {
    let config = WorldPartitionConfig::new()
        .with_cell_size(100.0)
        .with_hlod_distance(180.0)
        .with_load_radius(340.0)
        .with_unload_radius(420.0)
        .with_max_loads_per_step(16)
        .with_max_unloads_per_step(16);

    let mut partition = WorldPartition::new(config);
    // Cell (4, 0) center is at (450.0, 0.0, 50.0).
    let target = CellCoord::new(4, 0);
    partition.register_cell(target, CellAssetRef::procedural_for_coord(target, 42));

    // Distance 330 m (<= load_radius 340 m, > hlod_distance 180 m) -> loads HLOD proxy.
    let t0 = partition.step(DVec3::new(120.0, 0.0, 50.0), Vec3::X);
    assert_eq!(t0, vec![CellTransition::SwapToHlod(target)]);
    assert!(
        partition
            .cell_state(target)
            .is_some_and(CellState::is_hlod_proxy)
    );

    // Oscillate across cell boundary x = 100.0 and across load_radius = 340 m (distances 335..410 m,
    // all inside unload_radius = 420 m): zero load/unload thrashing!
    for x in [115.0, 95.0, 105.0, 45.0, 112.0, 80.0, 100.1, 99.9] {
        let step_transitions = partition.step(DVec3::new(x, 0.0, 50.0), Vec3::X);
        assert!(
            step_transitions.is_empty(),
            "unexpected transition inside outer hysteresis band at x={x}: {step_transitions:?}"
        );
        assert!(
            partition
                .cell_state(target)
                .is_some_and(CellState::is_hlod_proxy)
        );
    }

    // Move within hlod_distance = 180 m (x = 280.0 -> dist = 170 m) -> promotes to Loaded detail.
    let t_promote = partition.step(DVec3::new(280.0, 0.0, 50.0), Vec3::X);
    assert_eq!(t_promote, vec![CellTransition::LoadDetail(target)]);

    // Oscillate across hlod_distance = 180 m within inner hysteresis band (180..205 m -> x = 250..275):
    // stays Loaded without flickering back to HLOD!
    for x in [272.0, 260.0, 275.0, 255.0, 268.0] {
        let step_transitions = partition.step(DVec3::new(x, 0.0, 50.0), Vec3::X);
        assert!(
            step_transitions.is_empty(),
            "unexpected detail/HLOD flicker at x={x}: {step_transitions:?}"
        );
        assert!(
            partition
                .cell_state(target)
                .is_some_and(CellState::is_loaded_detail)
        );
    }

    // Retreat past unload_radius = 420 m (x = 20.0 -> dist = 430 m) -> unloads cleanly.
    let t_unload = partition.step(DVec3::new(20.0, 0.0, 50.0), Vec3::X);
    assert_eq!(t_unload, vec![CellTransition::Unload(target)]);
    assert!(
        partition
            .cell_state(target)
            .is_some_and(CellState::is_unloaded)
    );

    // Step forward into hysteresis deadband (x = 90.0 -> dist = 360 m > load_radius 340 m): stays Unloaded!
    let t_deadband = partition.step(DVec3::new(90.0, 0.0, 50.0), Vec3::X);
    assert!(t_deadband.is_empty());
    assert!(
        partition
            .cell_state(target)
            .is_some_and(CellState::is_unloaded)
    );
}

#[test]
fn per_frame_load_and_unload_budgets_cap_transitions_and_drain_cleanly() {
    let config = WorldPartitionConfig::new()
        .with_cell_size(100.0)
        .with_hlod_distance(0.0)
        .with_load_radius(500.0)
        .with_unload_radius(600.0)
        .with_max_loads_per_step(3)
        .with_max_unloads_per_step(4);

    let mut partition = WorldPartition::new(config);
    partition.register_grid(-1..=2, -1..=2, |c| CellAssetRef::procedural_for_coord(c, 7));
    assert_eq!(partition.stats().total_cells, 16);

    // All 16 cells lie within 250 m of (50, 0, 50) <= load_radius (500 m).
    let pos = DVec3::new(50.0, 0.0, 50.0);
    let expected_loads = [3_usize, 3, 3, 3, 3, 1];
    let mut loaded_so_far = 0_usize;
    for &expected in &expected_loads {
        let step_out = partition.step(pos, Vec3::NEG_Z);
        assert_eq!(step_out.len(), expected);
        assert!(
            step_out
                .iter()
                .all(|t| matches!(t, CellTransition::LoadDetail(_)))
        );
        loaded_so_far += expected;
        assert_eq!(partition.stats().loaded_detail, loaded_so_far);
        assert_eq!(partition.stats().pending_loads, 16 - loaded_so_far);
    }
    assert!(partition.is_settled());
    assert_eq!(partition.step(pos, Vec3::NEG_Z).len(), 0);

    // Teleport far outside unload_radius: must drain in 4 steps of 4 unloads each.
    let far_pos = DVec3::new(5_000.0, 0.0, 5_000.0);
    for step_num in 1..=4_usize {
        let step_out = partition.step(far_pos, Vec3::NEG_Z);
        assert_eq!(step_out.len(), 4);
        assert!(
            step_out
                .iter()
                .all(|t| matches!(t, CellTransition::Unload(_)))
        );
        assert_eq!(partition.stats().unloaded, step_num * 4);
    }
    assert!(partition.is_settled());
    assert_eq!(partition.stats().unloaded, 16);
}

#[test]
fn camera_cone_bias_prioritizes_forward_cells_before_equidistant_rear_cells() {
    let config = WorldPartitionConfig::new()
        .with_cell_size(100.0)
        .with_hlod_distance(600.0)
        .with_load_radius(600.0)
        .with_unload_radius(700.0)
        .with_max_loads_per_step(1)
        .with_camera_cone_bias(0.75);

    let mut partition = WorldPartition::new(config);
    // Observer at cell (0, 0) center (50, 0, 50) looking North (-Z).
    let ahead = CellCoord::new(0, -3); // center (50, -250): 300 m directly ahead (-Z)
    let side = CellCoord::new(3, 0); // center (350, 50): 300 m perpendicular (+X)
    let behind = CellCoord::new(0, 2); // center (50, 250): 200 m directly behind (+Z)

    for c in [behind, side, ahead] {
        partition.register_cell(c, CellAssetRef::procedural_for_coord(c, 99));
    }

    let obs = DVec3::new(50.0, 0.0, 50.0);
    let fwd = Vec3::NEG_Z;

    // Even though `behind` is 200 m away and `ahead` is 300 m away, `camera_cone_bias = 0.75`
    // ranks `ahead` (effective ~198 m) above `behind` (effective ~267 m) and `side` (300 m)!
    let first = partition.step(obs, fwd);
    assert_eq!(first, vec![CellTransition::LoadDetail(ahead)]);
    let second = partition.step(obs, fwd);
    assert_eq!(second, vec![CellTransition::LoadDetail(behind)]);
    let third = partition.step(obs, fwd);
    assert_eq!(third, vec![CellTransition::LoadDetail(side)]);
}

#[test]
fn hlod_transition_and_return_to_detail_round_trip_cleans_up_scene_nodes() {
    let config = WorldPartitionConfig::new()
        .with_cell_size(200.0)
        .with_hlod_distance(250.0)
        .with_load_radius(700.0)
        .with_unload_radius(820.0)
        .with_max_loads_per_step(8)
        .with_max_unloads_per_step(8);

    let mut partition = WorldPartition::new(config);
    let coord = CellCoord::new(0, 0); // center (100, 0, 100)
    partition.register_cell(coord, CellAssetRef::procedural(1, 0xABCD));

    let mut scene = Scene::new();
    let spawn_detail = |sc: &mut Scene, c: CellCoord, _: &CellAssetRef, origin: WorldOrigin| {
        let g = sc.add_group_with_origin(format!("detail_{c}"), origin, Transform::IDENTITY);
        let _ = sc.add_mesh_to(
            g,
            Mesh::new(BoxGeometry::new(20.0, 40.0, 20.0), StandardMaterial::gold()),
        );
        let _ = sc.add_mesh_to(
            g,
            Mesh::new(SphereGeometry::new(8.0, 12), StandardMaterial::obsidian())
                .with_xyz(0.0, 44.0, 0.0),
        );
        vec![g]
    };
    let spawn_hlod = |sc: &mut Scene, c: CellCoord, _: &CellAssetRef, origin: WorldOrigin| {
        let g = sc.add_group_with_origin(format!("hlod_{c}"), origin, Transform::IDENTITY);
        let _ = sc.add_mesh_to(
            g,
            Mesh::new(
                BoxGeometry::new(22.0, 48.0, 22.0),
                StandardMaterial::amber_core(),
            ),
        );
        Some(g)
    };

    // 1. Inside detail radius (dist = 50 m <= 250 m): 2 detail meshes live.
    let t1 = partition.step_scene(
        &mut scene,
        DVec3::new(150.0, 0.0, 100.0),
        Vec3::NEG_X,
        spawn_detail,
        spawn_hlod,
    );
    assert_eq!(t1, vec![CellTransition::LoadDetail(coord)]);
    assert_eq!(scene.meshes().len(), 2);
    assert_eq!(partition.stats().loaded_detail, 1);

    // 2. Move out to HLOD ring (dist = 500 m, in 250..=700 m): detail removed, 1 HLOD proxy live.
    let t2 = partition.step_scene(
        &mut scene,
        DVec3::new(600.0, 0.0, 100.0),
        Vec3::NEG_X,
        spawn_detail,
        spawn_hlod,
    );
    assert_eq!(t2, vec![CellTransition::SwapToHlod(coord)]);
    assert_eq!(scene.meshes().len(), 1);
    assert_eq!(partition.stats().hlod_proxies, 1);
    assert_eq!(partition.stats().loaded_detail, 0);

    // 3. Return to detail radius (dist = 80 m <= 250 m): HLOD proxy removed, 2 detail meshes live.
    let t3 = partition.step_scene(
        &mut scene,
        DVec3::new(180.0, 0.0, 100.0),
        Vec3::NEG_X,
        spawn_detail,
        spawn_hlod,
    );
    assert_eq!(t3, vec![CellTransition::LoadDetail(coord)]);
    assert_eq!(scene.meshes().len(), 2);
    assert_eq!(partition.stats().loaded_detail, 1);
    assert_eq!(partition.stats().hlod_proxies, 0);

    // 4. Leave unload_radius (dist = 1,000 m > 820 m): all nodes cleanly removed!
    let t4 = partition.step_scene(
        &mut scene,
        DVec3::new(1100.0, 0.0, 100.0),
        Vec3::NEG_X,
        spawn_detail,
        spawn_hlod,
    );
    assert_eq!(t4, vec![CellTransition::Unload(coord)]);
    assert_eq!(scene.meshes().len(), 0);
    assert_eq!(scene.graph().len(), 0);
}

#[test]
fn dvec3_precision_at_100_km_matches_origin_partition_bit_for_bit() {
    let config = WorldPartitionConfig::new()
        .with_cell_size(200.0)
        .with_hlod_distance(350.0)
        .with_load_radius(720.0)
        .with_unload_radius(820.0)
        .with_max_loads_per_step(3)
        .with_max_unloads_per_step(4)
        .with_camera_cone_bias(0.6);

    // 500 cells * 200 m = 100,000.0 m (100 km) East & North!
    let cell_shift = 500_i32;
    let world_shift = DVec3::new(100_000.0, 0.0, 100_000.0);

    let mut near = WorldPartition::new(config);
    let mut far = WorldPartition::new(config);
    for z in -3..=3 {
        for x in -3..=3 {
            let near_c = CellCoord::new(x, z);
            let far_c = CellCoord::new(x + cell_shift, z + cell_shift);
            near.register_cell(near_c, CellAssetRef::procedural(0, 1));
            far.register_cell(far_c, CellAssetRef::procedural(0, 1));
        }
    }

    let local_waypoints = [
        (DVec3::new(42.125, 30.0, -18.75), Vec3::new(0.6, 0.0, -0.8)),
        (DVec3::new(42.125, 30.0, -18.75), Vec3::new(0.6, 0.0, -0.8)),
        (DVec3::new(199.995, 30.0, 12.5), Vec3::new(1.0, 0.0, 0.0)),
        (DVec3::new(200.005, 30.0, 12.5), Vec3::new(1.0, 0.0, 0.0)),
        (DVec3::new(515.25, 30.0, 310.5), Vec3::new(0.5, -0.1, 0.85)),
    ];

    for (local_pos, fwd) in local_waypoints {
        let near_t = near.step(local_pos, fwd);
        let far_t = far.step(world_shift + local_pos, fwd);
        assert_eq!(near_t.len(), far_t.len());
        for (nt, ft) in near_t.iter().zip(far_t.iter()) {
            let shifted_nt = match *nt {
                CellTransition::LoadDetail(c) => {
                    CellTransition::LoadDetail(CellCoord::new(c.x + cell_shift, c.z + cell_shift))
                }
                CellTransition::SwapToHlod(c) => {
                    CellTransition::SwapToHlod(CellCoord::new(c.x + cell_shift, c.z + cell_shift))
                }
                CellTransition::Unload(c) => {
                    CellTransition::Unload(CellCoord::new(c.x + cell_shift, c.z + cell_shift))
                }
            };
            assert_eq!(shifted_nt, *ft);
        }
        assert_eq!(near.stats(), far.stats());

        // Verify relative f32 offset from recommended WorldOrigin is exact at 100 km.
        let near_rel = near.recommended_world_origin().relative_f32(local_pos);
        let far_rel = far
            .recommended_world_origin()
            .relative_f32(world_shift + local_pos);
        assert!((near_rel - far_rel).length() < 1.0e-5);
    }
}

#[test]
fn replay_determinism_is_bit_exact_independent_of_cell_registration_order() {
    let config = WorldPartitionConfig::new()
        .with_cell_size(150.0)
        .with_hlod_distance(280.0)
        .with_load_radius(580.0)
        .with_unload_radius(660.0)
        .with_max_loads_per_step(2)
        .with_max_unloads_per_step(2)
        .with_camera_cone_bias(0.55);

    let mut coords: Vec<CellCoord> = Vec::new();
    for z in -3..=3 {
        for x in -3..=3 {
            coords.push(CellCoord::new(x, z));
        }
    }

    let mut forward_order = WorldPartition::new(config);
    for &c in &coords {
        forward_order.register_cell(c, CellAssetRef::procedural_for_coord(c, 0x1234_5678));
    }

    let mut reverse_order = WorldPartition::new(config);
    for &c in coords.iter().rev() {
        reverse_order.register_cell(c, CellAssetRef::procedural_for_coord(c, 0x1234_5678));
    }

    for i in 0..24_u32 {
        let angle = f64::from(i) * 0.27;
        let pos = DVec3::new(angle.cos() * 380.0, 25.0, angle.sin() * 380.0);
        let fwd = Vec3::new(-(angle.sin() as f32), 0.0, angle.cos() as f32);

        let ta = forward_order.step(pos, fwd);
        let tb = reverse_order.step(pos, fwd);
        assert_eq!(ta, tb);
        assert_eq!(forward_order.stats(), reverse_order.stats());

        for &c in &coords {
            let sa = forward_order.cell_state(c);
            let sb = reverse_order.cell_state(c);
            assert_eq!(sa, sb);
            if let (
                Some(CellState::QueuedLoad { priority: pa }),
                Some(CellState::QueuedLoad { priority: pb }),
            ) = (sa, sb)
            {
                assert_eq!(pa.to_bits(), pb.to_bits());
            }
        }
    }
}

#[test]
fn relicpack_bundle_entries_stream_in_and_out_with_floating_origin() -> Result<(), BundleError> {
    let coord = CellCoord::new(50, -40);
    let asset_ref = CellAssetRef::bundle_for_coord("archipelago", coord);
    let detail_name = asset_ref.detail_bundle_entry().unwrap_or("");
    let hlod_name = asset_ref.hlod_bundle_entry().unwrap_or("");

    let mut writer = BundleWriter::new();
    writer.add_mesh(
        detail_name,
        &BoxGeometry::new(18.0, 50.0, 18.0).to_mesh_data(),
    );
    writer.add_material(detail_name, &StandardMaterial::gold());
    writer.add_mesh(
        hlod_name,
        &BoxGeometry::new(20.0, 52.0, 20.0).to_mesh_data(),
    );
    writer.add_material(hlod_name, &StandardMaterial::amber_core());
    let pack_bytes = writer.finish()?;
    let bundle = AssetBundle::from_bytes(&pack_bytes)?;

    let config = WorldPartitionConfig::new()
        .with_cell_size(200.0)
        .with_hlod_distance(250.0)
        .with_load_radius(600.0)
        .with_unload_radius(700.0);
    let mut partition = WorldPartition::new(config);
    partition.register_cell(coord, asset_ref);

    let cell_center = coord.world_center(200.0);
    let mut scene = Scene::new().with_world_origin(cell_center);

    let spawn_detail = |sc: &mut Scene, _: CellCoord, a: &CellAssetRef, origin: WorldOrigin| {
        a.detail_bundle_entry()
            .and_then(|name| spawn_bundle_entry_anchored(&bundle, name, sc, origin))
            .into_iter()
            .collect()
    };
    let spawn_hlod = |sc: &mut Scene, _: CellCoord, a: &CellAssetRef, origin: WorldOrigin| {
        a.hlod_bundle_entry()
            .and_then(|name| spawn_bundle_entry_anchored(&bundle, name, sc, origin))
    };

    let t_detail = partition.step_scene(
        &mut scene,
        cell_center,
        Vec3::NEG_Z,
        spawn_detail,
        spawn_hlod,
    );
    assert_eq!(t_detail, vec![CellTransition::LoadDetail(coord)]);
    assert_eq!(scene.meshes().len(), 1);
    assert!((scene.world_position_f64(scene.meshes()[0].node) - cell_center).length() < 1.0e-6);

    let t_hlod = partition.step_scene(
        &mut scene,
        cell_center + DVec3::new(400.0, 0.0, 0.0),
        Vec3::NEG_Z,
        spawn_detail,
        spawn_hlod,
    );
    assert_eq!(t_hlod, vec![CellTransition::SwapToHlod(coord)]);
    assert_eq!(scene.meshes().len(), 1);

    Ok(())
}
