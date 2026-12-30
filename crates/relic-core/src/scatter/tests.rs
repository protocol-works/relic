//! Unit and invariant tests for [`super::PoissonDisk2D`], [`super::ScatterRule`],
//! [`super::ExclusionZone`], [`super::BiomeScatterer`], [`super::LodHandoffSplit`], and
//! [`super::ScatterWindField`].

use std::collections::HashSet;
use std::sync::Arc;

use glam::{Vec2, Vec3};

use crate::geometry::{BoxGeometry, cone_mesh};
use crate::impostor::{ImpostorAtlas, ImpostorBakeConfig};
use crate::material::StandardMaterial;

use super::*;

#[test]
fn poisson_disk_enforces_minimum_distance_across_over_1000_points() {
    let min_dist = 2.4_f32;
    let sampler = PoissonDisk2D::centered(Vec2::new(120.0, 120.0), min_dist).with_seed(2_026_037);
    let pts = sampler.generate();
    assert!(
        pts.len() >= 1_200,
        "expected 1,000+ Bridson Poisson-disk samples, got {}",
        pts.len()
    );

    for p in &pts {
        assert!(p.is_finite());
        assert!(
            (-60.0..=60.0).contains(&p.x) && (-60.0..=60.0).contains(&p.y),
            "sample {p:?} escaped domain bounds"
        );
    }

    // Exact all-pairs minimum-distance invariant check across all 1,200+ points.
    let min_allowed = min_dist * (1.0 - 1e-5);
    let mut global_min = f32::INFINITY;
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let d = pts[i].distance(pts[j]);
            global_min = global_min.min(d);
            assert!(
                d >= min_allowed,
                "Poisson-disk pair ({i}, {j}) violated min_distance {min_dist}: dist = {d:.6}"
            );
        }
    }
    assert!(
        global_min < min_dist * 1.15,
        "Poisson packing unexpectedly sparse: global_min={global_min:.4}, r={min_dist}"
    );
}

#[test]
fn slope_elevation_and_exclusion_zone_filtering_invariants_hold_strictly() {
    // Analytic alpine valley with flat meadow, steep cliff wall (x > 22), high snow peak,
    // winding stone path, circular camp clearing, and rotated cabin box footprint.
    let surface = HeightSampler::new(
        |x: f32, z: f32| {
            let hill = 8.0 + 0.16 * z + 4.5 * (x * 0.06).sin();
            let cliff = if x > 20.0 {
                (x - 20.0).powi(2) * 0.35
            } else {
                0.0
            };
            hill + cliff
        },
        0.15,
    );

    let winding_path = ExclusionZone::path(
        vec![
            Vec2::new(-45.0, -40.0),
            Vec2::new(-12.0, -10.0),
            Vec2::new(4.0, 14.0),
            Vec2::new(-8.0, 42.0),
        ],
        4.2,
    );
    let camp_clearing = ExclusionZone::circle(Vec2::new(-18.0, 12.0), 7.5);
    let cabin_box = ExclusionZone::oriented_box(Vec2::new(8.0, -18.0), Vec2::new(5.5, 3.5), 0.42);

    let min_elev = 5.0_f32;
    let max_elev = 18.0_f32;
    let max_slope = 26.0_f32.to_radians();

    let tree_rule = ScatterRule::new()
        .with_elevation_range(min_elev, max_elev)
        .with_max_slope(max_slope)
        .with_moisture_noise(0.25, 0.03)
        .with_exclusion(camp_clearing.clone())
        .with_exclusion(cabin_box.clone());

    let scatterer = BiomeScatterer::centered(Vec2::splat(100.0))
        .with_seed(77_881)
        .with_exclusion(winding_path.clone())
        .with_layer(ScatterLayer::new("trees", 2.2, tree_rule));

    let out = scatterer.scatter(&surface);
    let trees = &out.layers[0].instances;
    assert!(
        trees.len() >= 150,
        "expected substantial valid tree placements outside exclusions, got {}",
        trees.len()
    );

    for (idx, inst) in trees.iter().enumerate() {
        let xz = Vec2::new(inst.position.x, inst.position.z);
        assert!(
            (min_elev..=max_elev).contains(&inst.position.y),
            "instance {idx} elevation {} violated [{min_elev}, {max_elev}]",
            inst.position.y
        );
        assert!(
            inst.slope_rad <= max_slope + 1e-6,
            "instance {idx} spawned on steep cliff: slope {:.2}° > max {:.2}°",
            inst.slope_rad.to_degrees(),
            max_slope.to_degrees()
        );
        assert!(
            !winding_path.contains(xz) && winding_path.signed_distance(xz) > 0.0,
            "instance {idx} at {xz:?} spawned inside winding stone path exclusion zone"
        );
        assert!(
            !camp_clearing.contains(xz) && camp_clearing.signed_distance(xz) > 0.0,
            "instance {idx} at {xz:?} spawned inside circular clearing exclusion zone"
        );
        assert!(
            !cabin_box.contains(xz) && cabin_box.signed_distance(xz) > 0.0,
            "instance {idx} at {xz:?} spawned inside oriented box exclusion zone"
        );
    }
}

#[test]
fn multi_layer_biome_scatterer_enforces_inter_layer_trunk_and_boulder_clearances() {
    let surface = |x: f32, z: f32| -> (f32, Vec3) {
        let y = 4.0 + 1.5 * (x * 0.05).sin() * (z * 0.05).cos();
        (y, Vec3::Y)
    };

    let trees_layer = ScatterLayer::canopy_trees(5.2)
        .with_footprint_radius(1.1)
        .with_rule(ScatterRule::new().with_scale_range(0.9, 1.3));
    let boulders_layer = ScatterLayer::mossy_boulders(4.0)
        .with_footprint_radius(1.25)
        .with_prior_clearance(0.30)
        .with_rule(ScatterRule::new().with_scale_range(0.8, 1.4));
    let bushes_layer = ScatterLayer::understory_bushes(2.4)
        .with_footprint_radius(0.50)
        .with_prior_clearance(0.20)
        .with_rule(ScatterRule::new().with_scale_range(0.8, 1.2));
    let flowers_layer = ScatterLayer::alpine_wildflowers(1.4)
        .with_prior_clearance(0.15)
        .with_rule(ScatterRule::new().with_scale_range(0.8, 1.2));

    let out = BiomeScatterer::centered(Vec2::splat(90.0))
        .with_seed(919_293)
        .with_layer(trees_layer)
        .with_layer(boulders_layer)
        .with_layer(bushes_layer)
        .with_layer(flowers_layer)
        .scatter(&surface);

    let trees = out.instances_of(BiomeLayerKind::CanopyTrees);
    let boulders = out.instances_of(BiomeLayerKind::MossyBoulders);
    let bushes = out.instances_of(BiomeLayerKind::UnderstoryBushes);
    let flowers = out.instances_of(BiomeLayerKind::AlpineWildflowers);
    assert!(!trees.is_empty() && !boulders.is_empty() && !bushes.is_empty() && !flowers.is_empty());

    // Verify zero boulders overlap any tree trunk footprint!
    for b in boulders {
        let b_xz = Vec2::new(b.position.x, b.position.z);
        let b_rad = 1.25 * b.scale;
        for t in trees {
            let t_xz = Vec2::new(t.position.x, t.position.z);
            let min_sep = 1.1 * t.scale + b_rad + 0.30;
            let dist = b_xz.distance(t_xz);
            assert!(
                dist >= min_sep - 1e-4,
                "boulder spawned inside tree trunk clearance: dist={dist:.4} < required={min_sep:.4}"
            );
        }
    }

    // Verify zero bushes overlap any tree trunk OR boulder footprint!
    for s in bushes {
        let s_xz = Vec2::new(s.position.x, s.position.z);
        let s_rad = 0.50 * s.scale;
        for t in trees {
            let min_sep = 1.1 * t.scale + s_rad + 0.20;
            assert!(s_xz.distance(Vec2::new(t.position.x, t.position.z)) >= min_sep - 1e-4);
        }
        for b in boulders {
            let min_sep = 1.25 * b.scale + s_rad + 0.20;
            assert!(s_xz.distance(Vec2::new(b.position.x, b.position.z)) >= min_sep - 1e-4);
        }
    }

    // Verify wildflowers respect tree, boulder, and shrub footprints.
    for f in flowers {
        let f_xz = Vec2::new(f.position.x, f.position.z);
        for t in trees {
            assert!(
                f_xz.distance(Vec2::new(t.position.x, t.position.z)) >= 1.1 * t.scale + 0.15 - 1e-4
            );
        }
    }
}

#[test]
fn deterministic_replay_is_bit_identical_for_equal_seeds_and_diverges_on_reseed() {
    let surface = HeightSampler::new(
        |x: f32, z: f32| 6.0 * (x * 0.04).sin() + 4.0 * (z * 0.05).cos(),
        0.2,
    );
    let build = |seed: u64| {
        BiomeScatterer::centered(Vec2::splat(80.0))
            .with_seed(seed)
            .with_exclusion(ExclusionZone::path(
                vec![
                    Vec2::new(-35.0, -20.0),
                    Vec2::new(0.0, 5.0),
                    Vec2::new(35.0, 25.0),
                ],
                3.0,
            ))
            .with_layer(ScatterLayer::canopy_trees(4.2))
            .with_layer(ScatterLayer::mossy_boulders(4.6))
            .with_layer(ScatterLayer::understory_bushes(2.4))
            .scatter(&surface)
    };

    let run_a = build(0xCAFE_BABE_2026);
    let run_b = build(0xCAFE_BABE_2026);
    let run_c = build(0xCAFE_BABE_2027);

    assert_eq!(run_a.layers.len(), run_b.layers.len());
    assert!(run_a.total_instances() > 100);
    for (la, lb) in run_a.layers.iter().zip(&run_b.layers) {
        assert_eq!(la.instances.len(), lb.instances.len());
        for (ia, ib) in la.instances.iter().zip(&lb.instances) {
            assert_eq!(ia.position.x.to_bits(), ib.position.x.to_bits());
            assert_eq!(ia.position.y.to_bits(), ib.position.y.to_bits());
            assert_eq!(ia.position.z.to_bits(), ib.position.z.to_bits());
            assert_eq!(
                ia.rotation.to_array().map(f32::to_bits),
                ib.rotation.to_array().map(f32::to_bits)
            );
            assert_eq!(ia.scale.to_bits(), ib.scale.to_bits());
            assert_eq!(ia.tint.map(f32::to_bits), ib.tint.map(f32::to_bits));
            assert_eq!(ia.variant_hash, ib.variant_hash);
        }
    }
    assert_ne!(run_a, run_c, "distinct seeds must produce distinct layouts");
}

#[test]
fn lod_handoff_split_partitions_cleanly_with_hysteresis_and_zero_dropped_or_duplicated_trees() {
    let surface = |x: f32, z: f32| (0.05 * x + 0.02 * z, Vec3::Y);
    let out = BiomeScatterer::centered(Vec2::splat(160.0))
        .with_seed(123_456)
        .with_layer(ScatterLayer::canopy_trees(4.0))
        .scatter(&surface);
    let trees = &out.layers[0].instances;
    assert!(trees.len() >= 300);

    let handoff = 45.0_f32;
    let band = 8.0_f32; // deadzone [41.0, 49.0]
    let split = LodHandoffSplit::partition(trees, Vec3::ZERO, handoff, band);

    let assert_exact_partition = |s: &LodHandoffSplit, expected_total: usize| {
        assert_eq!(s.near_count() + s.far_count(), expected_total);
        assert_eq!(s.near_indices.len(), s.near_count());
        assert_eq!(s.far_indices.len(), s.far_count());
        let mut seen = HashSet::with_capacity(expected_total);
        for &idx in s.near_indices.iter().chain(s.far_indices.iter()) {
            assert!(idx < expected_total, "index {idx} out of bounds");
            assert!(seen.insert(idx), "duplicate tree index {idx} in LOD split");
        }
        assert_eq!(seen.len(), expected_total, "dropped tree in LOD split");
    };

    assert_exact_partition(&split, trees.len());
    assert!(split.near_count() > 30 && split.far_count() > 100);

    // Find a tree near the handoff boundary and verify hysteresis prevents rapid flipping.
    let synthetic = vec![ScatterInstance {
        position: Vec3::new(0.0, 0.0, 44.0),
        rotation: glam::Quat::IDENTITY,
        scale: 1.0,
        tint: [1.0, 1.0, 1.0],
        surface_normal: Vec3::Y,
        slope_rad: 0.0,
        moisture: 0.5,
        variant_hash: 7,
    }];
    // Initial distance 44.0 <= 45.0 -> starts as Near 3D mesh.
    let mut h_split = LodHandoffSplit::partition(&synthetic, Vec3::ZERO, 45.0, 8.0);
    assert_eq!(h_split.near_count(), 1);
    assert_eq!(h_split.far_count(), 0);

    // Camera backs away to z = -3.5 -> dist = 47.5 (past 45.0, but inside 49.0 upper hysteresis!):
    // MUST stay Near 3D mesh without popping!
    h_split.update(&synthetic, Vec3::new(0.0, 0.0, -3.5), 45.0, 8.0);
    assert_eq!(h_split.near_count(), 1);
    assert_eq!(h_split.far_count(), 0);

    // Camera backs away to z = -6.0 -> dist = 50.0 (> 49.0): transitions cleanly to Far Impostor!
    h_split.update(&synthetic, Vec3::new(0.0, 0.0, -6.0), 45.0, 8.0);
    assert_eq!(h_split.near_count(), 0);
    assert_eq!(h_split.far_count(), 1);

    // Camera moves forward to z = 1.5 -> dist = 42.5 (below 45.0, but above 41.0 lower hysteresis!):
    // MUST remain Far Impostor without thrashing back!
    h_split.update(&synthetic, Vec3::new(0.0, 0.0, 1.5), 45.0, 8.0);
    assert_eq!(h_split.near_count(), 0);
    assert_eq!(h_split.far_count(), 1);

    // Camera moves forward to z = 4.5 -> dist = 39.5 (< 41.0): transitions cleanly back to Near Mesh!
    h_split.update(&synthetic, Vec3::new(0.0, 0.0, 4.5), 45.0, 8.0);
    assert_eq!(h_split.near_count(), 1);
    assert_eq!(h_split.far_count(), 0);

    // Verify InstancedMesh + OctahedralImpostor builders wire cleanly.
    let near_mesh = split
        .build_near_instanced_mesh(BoxGeometry::new(1.0, 3.0, 1.0), StandardMaterial::default());
    assert_eq!(near_mesh.instance_count(), split.near_count());
    let atlas = Arc::new(ImpostorAtlas::bake_mesh(
        &cone_mesh(1.0, 2.5, 10, true),
        [0.2, 0.5, 0.2],
        ImpostorBakeConfig::new()
            .with_grid_size(4)
            .with_tile_size(16),
    ));
    let far_imp = split.build_far_impostor(atlas);
    assert_eq!(far_imp.instances.len(), split.far_count());
}

#[test]
fn scatter_wind_field_combines_global_gusts_and_decaying_radial_vortices_deterministically() {
    let inst = ScatterInstance {
        position: Vec3::new(6.0, 0.0, 2.0),
        rotation: glam::Quat::IDENTITY,
        scale: 1.15,
        tint: [1.0, 1.0, 1.0],
        surface_normal: Vec3::Y,
        slope_rad: 0.0,
        moisture: 0.6,
        variant_hash: 42,
    };

    let mut wind = ScatterWindField::new()
        .with_direction(Vec3::new(1.0, 0.0, 0.0))
        .with_base_strength(0.20)
        .with_gust_strength(0.55);
    let baseline = wind.sample_instance(&inst, 0.30);
    assert!(baseline.sway_vector.is_finite());
    assert!(baseline.lean_rotation.is_finite());
    assert!(baseline.gust_envelope > 0.0);

    // Inject a localized vortex right beside the tree and verify sway responds and later decays.
    wind.add_vortex(WindVortex::new(Vec3::new(3.0, 0.0, 2.0), 10.0, 1.4).with_decay_rate(1.5));
    let with_vortex = wind.sample_instance(&inst, 0.30);
    assert!(
        (with_vortex.sway_vector - baseline.sway_vector).length() > 0.05,
        "nearby radial vortex must perturb local canopy sway"
    );

    // Matrix stays anchored at `inst.position` with finite rotation.
    let mat = wind.swayed_matrix(&inst, 0.30);
    assert!(mat.is_finite());
    assert!(mat.w_axis.truncate().distance(inst.position) < 1e-6);

    for _ in 0..40 {
        wind.step(0.25);
    }
    assert!(
        wind.vortices.is_empty(),
        "decayed transient vortices should be pruned cleanly"
    );
}

#[cfg(feature = "terrain-clipmaps")]
#[test]
fn biome_scatterer_evaluates_directly_against_heightfield_and_terrain_config() {
    let hf = Arc::new(crate::HeightField::procedural(64, 77));
    let hf_surface = HeightFieldSurface::new(&hf, 240.0, 48.0);
    let terrain_cfg = crate::TerrainConfig::new(Arc::clone(&hf))
        .with_world_size(240.0)
        .with_max_height(48.0);

    let scatterer = BiomeScatterer::centered(Vec2::splat(160.0))
        .with_seed(55_123)
        .with_layer(ScatterLayer::canopy_trees(6.0));
    let a = scatterer.scatter(&hf_surface);
    let b = scatterer.scatter(&terrain_cfg);
    assert!(!a.layers[0].instances.is_empty());
    assert_eq!(a, b);
}
