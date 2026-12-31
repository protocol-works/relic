//! Unit tests for 3D Voronoi fracturing: volume conservation, watertight outward normals,
//! planar interior UVs, deterministic seed replay, impact concentration, and bond symmetry.

use glam::Vec3;

use super::*;
use crate::geometry::sphere_mesh;
use crate::mesh_tests::{
    assert_faces_match_normals, assert_watertight, signed_volume, surface_area,
};

#[test]
fn fracture_box_conserves_volume_and_every_shard_is_watertight_with_outward_normals() {
    for (half_extents, count, seed) in [
        (Vec3::new(0.5, 0.5, 0.5), 1, 7),
        (Vec3::new(0.5, 0.5, 0.5), 2, 11),
        (Vec3::new(0.6, 1.4, 0.45), 12, 19),
        (Vec3::new(1.0, 2.0, 0.75), 32, 42),
        (Vec3::new(0.8, 0.8, 0.8), 64, 99),
    ] {
        let cfg = FractureConfig::new(count)
            .with_seed(seed)
            .with_interior_uv_scale(2.5);
        let pattern = VoronoiFracturer::fracture_box(half_extents, &cfg);

        assert_eq!(pattern.shard_count(), count);
        let expected_vol = 8.0 * half_extents.x * half_extents.y * half_extents.z;
        assert!(
            (pattern.original_volume - expected_vol).abs() / expected_vol < 1e-5,
            "original box volume mismatch: got {}, expected {expected_vol}",
            pattern.original_volume
        );

        let mut mesh_vol_sum = 0.0_f32;
        for (idx, shard) in pattern.shards.iter().enumerate() {
            assert!(shard.volume > 0.0, "shard {idx} has non-positive volume");
            assert!(shard.centroid.is_finite());
            assert!(shard.half_extents.min_element() > 0.0);
            assert_faces_match_normals(&shard.mesh);
            assert_watertight(&shard.mesh);

            for v in &shard.mesh.vertices {
                let len = Vec3::from(v.normal).length();
                assert!(
                    (len - 1.0).abs() < 1e-3,
                    "unnormalized normal on shard {idx}"
                );
                assert!(
                    v.uv[0].is_finite()
                        && v.uv[1].is_finite()
                        && v.uv[0] >= -1e-5
                        && v.uv[1] >= -1e-5,
                    "invalid UV {:?} on shard {idx}",
                    v.uv
                );
            }

            let sv = signed_volume(&shard.mesh);
            assert!(
                (sv - shard.volume).abs() / shard.volume.max(1e-6) < 1e-3,
                "shard {idx} signed mesh volume {sv} differs from reported {}",
                shard.volume
            );
            mesh_vol_sum += sv;
        }

        let rel_err = (pattern.total_shard_volume() - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 0.01,
            "Voronoi volume error {:.6}% exceeded 1% budget",
            rel_err * 100.0
        );
        let mesh_rel_err = (mesh_vol_sum - expected_vol).abs() / expected_vol;
        assert!(
            mesh_rel_err < 0.01,
            "Mesh signed volume error {:.6}% exceeded 1% budget",
            mesh_rel_err * 100.0
        );
    }
}

#[test]
fn fracture_convex_polyhedron_handles_columns_obelisks_and_spheres_within_one_percent_volume() {
    let column = ConvexPolyhedron::from_frustum(0.48, 0.40, 2.8, 16);
    let obelisk = ConvexPolyhedron::from_obelisk(0.45, 0.28, 2.6, 0.55);
    let sphere_data = sphere_mesh(0.85, 10, 16);
    let sphere = ConvexPolyhedron::from_convex_mesh(&sphere_data).expect("convex sphere mesh");

    for (label, poly, count) in [
        ("column", &column, 24_usize),
        ("obelisk", &obelisk, 28_usize),
        ("sphere", &sphere, 20_usize),
    ] {
        let cfg = FractureConfig::new(count)
            .with_seed(314)
            .with_impact(Vec3::new(0.1, 0.2, 0.35), 0.6);
        let pattern = VoronoiFracturer::fracture_convex_polyhedron(poly, &cfg);
        assert_eq!(pattern.shard_count(), count, "{label} shard count");

        for (i, shard) in pattern.shards.iter().enumerate() {
            assert_faces_match_normals(&shard.mesh);
            assert_watertight(&shard.mesh);
            assert!(
                signed_volume(&shard.mesh) > 0.0,
                "{label} shard {i} must have positive outward signed volume"
            );
        }

        let err = (pattern.total_shard_volume() - pattern.original_volume).abs()
            / pattern.original_volume;
        assert!(
            err < 0.01,
            "{label} volume conservation error {:.5}% >= 1%",
            err * 100.0
        );

        // Total shard surface area equals original exterior area + 2 * total shared bond contact area.
        let orig_area = poly.surface_area();
        let total_shard_area: f32 = pattern.shards.iter().map(|s| surface_area(&s.mesh)).sum();
        let bond_area_twice: f32 = 2.0 * pattern.bonds.iter().map(|b| b.contact_area).sum::<f32>();
        let area_err = (total_shard_area - (orig_area + bond_area_twice)).abs() / orig_area;
        assert!(
            area_err < 0.01,
            "{label} surface/bond area balance off by {:.4}% (total={total_shard_area}, orig={orig_area}, 2*bonds={bond_area_twice})",
            area_err * 100.0
        );
    }
}

#[test]
fn deterministic_seed_replay_produces_bit_identical_shards_and_bonds() {
    let he = Vec3::new(0.7, 1.5, 0.6);
    let cfg = FractureConfig::new(28)
        .with_seed(2026)
        .with_impact(Vec3::new(0.2, -0.4, 0.6), 0.75)
        .with_interior_uv_scale(3.0);

    let first = VoronoiFracturer::fracture_box(he, &cfg);
    let second = VoronoiFracturer::fracture_box(he, &cfg);
    assert_eq!(
        first, second,
        "identical seed + config must replay bit-identically"
    );

    let different = VoronoiFracturer::fracture_box(he, &cfg.with_seed(2027));
    assert_ne!(
        first.shards[0].centroid, different.shards[0].centroid,
        "distinct seeds must produce distinct Voronoi decompositions"
    );
}

#[test]
fn fracture_bonds_are_symmetric_unique_and_oriented_from_a_to_b() {
    let he = Vec3::new(0.9, 1.2, 0.9);
    let cfg = FractureConfig::new(40).with_seed(77);
    let pattern = VoronoiFracturer::fracture_box(he, &cfg);
    assert!(!pattern.bonds.is_empty());

    // With 40 shards in a cube, internal core shards (`is_exterior == false`) as well as exterior
    // boundary shards (`is_exterior == true`) exist, and every shard has >= 1 structural bond.
    assert!(pattern.shards.iter().any(|s| s.is_exterior));
    let mut degree = vec![0_usize; pattern.shard_count()];

    for pair in pattern.bonds.windows(2) {
        assert!(
            (pair[0].shard_a, pair[0].shard_b) < (pair[1].shard_a, pair[1].shard_b),
            "bonds must be strictly sorted and unique by (shard_a, shard_b)"
        );
    }

    for bond in &pattern.bonds {
        assert!(bond.shard_a < bond.shard_b);
        assert!(bond.shard_b < pattern.shard_count());
        assert!(bond.contact_area > 0.0);
        assert!((bond.normal.length() - 1.0).abs() < 1e-4);

        degree[bond.shard_a] += 1;
        degree[bond.shard_b] += 1;

        assert_eq!(bond.other_shard(bond.shard_a), Some(bond.shard_b));
        assert_eq!(bond.other_shard(bond.shard_b), Some(bond.shard_a));
        assert_eq!(bond.other_shard(usize::MAX), None);

        let na = bond
            .outward_normal_from(bond.shard_a)
            .expect("normal from a");
        let nb = bond
            .outward_normal_from(bond.shard_b)
            .expect("normal from b");
        assert!(
            (na + nb).length() < 1e-6,
            "reciprocal normals must be exact opposites"
        );

        let ca = pattern.shards[bond.shard_a].centroid;
        let cb = pattern.shards[bond.shard_b].centroid;
        assert!(
            bond.normal.dot(cb - ca) > 0.0,
            "bond normal must point from shard_a toward shard_b"
        );
    }

    assert!(
        degree.iter().all(|&d| d >= 1),
        "every shard in a multi-shard Voronoi partition must be bonded to at least one neighbor"
    );
}

#[test]
fn impact_concentration_clusters_smaller_denser_shards_around_impact_point() {
    let he = Vec3::new(1.0, 2.0, 1.0);
    let impact = Vec3::new(0.0, -1.2, 0.85);
    let cfg = FractureConfig::new(36)
        .with_seed(13)
        .with_impact(impact, 0.85);
    let pattern = VoronoiFracturer::fracture_box(he, &cfg);

    let mut near_vols = Vec::new();
    let mut far_vols = Vec::new();
    for shard in &pattern.shards {
        if shard.centroid.distance(impact) < 1.0 {
            near_vols.push(shard.volume);
        } else {
            far_vols.push(shard.volume);
        }
    }
    assert!(!near_vols.is_empty() && !far_vols.is_empty());
    let avg_near = near_vols.iter().sum::<f32>() / (near_vols.len() as f32);
    let avg_far = far_vols.iter().sum::<f32>() / (far_vols.len() as f32);
    assert!(
        avg_near < avg_far * 0.65,
        "shards near impact should be noticeably finer (avg_near={avg_near}, avg_far={avg_far})"
    );
}

#[test]
fn interior_uv_scale_linearly_scales_fracture_face_uvs() {
    let he = Vec3::splat(0.6);
    let p1 = VoronoiFracturer::fracture_box(
        he,
        &FractureConfig::new(8)
            .with_seed(5)
            .with_interior_uv_scale(1.0),
    );
    let p3 = VoronoiFracturer::fracture_box(
        he,
        &FractureConfig::new(8)
            .with_seed(5)
            .with_interior_uv_scale(3.0),
    );

    let max_uv_1 = p1
        .shards
        .iter()
        .flat_map(|s| s.mesh.vertices.iter())
        .fold(0.0_f32, |acc, v| acc.max(v.uv[0]).max(v.uv[1]));
    let max_uv_3 = p3
        .shards
        .iter()
        .flat_map(|s| s.mesh.vertices.iter())
        .fold(0.0_f32, |acc, v| acc.max(v.uv[0]).max(v.uv[1]));
    assert!(
        max_uv_3 > max_uv_1 * 2.0,
        "3x interior_uv_scale should expand planar interior UV spans (max1={max_uv_1}, max3={max_uv_3})"
    );
}
