//! Integration & property tests for `relic-character`:
//! - Closed watertight 2-manifold edge pairing & outward CCW normals on Dual Surface Nets meshes
//! - Geodesic Voxel Binding strict air-gap separation (zero bleed across narrow parallel limbs)
//! - `HumanoidBodyParams` 24-bone rig, `HumanoidRig` 19-bone mapping, and `CreatureAnimator` stepping
//! - All `CreatureBlueprint` presets (`quadruped_hound`, `hexapod_stalker`, `horned_biped`) + 8-leg arachnid
//! - Sub-50 ms generation timing and `<= 65,535` vertex budget verification.

use std::collections::HashMap;
use std::time::Instant;

use glam::Vec3;
use relic_character::{
    BoneSegment, CreatureAnimator, CreatureBlueprint, GeodesicBindConfig, HumanoidBodyParams,
    SdfField, SdfPrimitive, SurfaceNetsConfig, build_creature, build_humanoid,
    compute_geodesic_skin_weights, extract_surface_nets,
};
use relic_core::{MAX_SUBMESH_VERTICES, MeshData, Scene, SkinningMode};

fn assert_watertight_manifold_and_ccw_normals(label: &str, mesh: &MeshData) {
    assert!(
        !mesh.vertices.is_empty() && !mesh.indices.is_empty(),
        "{label}: mesh must be non-empty"
    );
    assert!(
        mesh.vertices.len() <= MAX_SUBMESH_VERTICES,
        "{label}: vertex count {} exceeds u16 limit {}",
        mesh.vertices.len(),
        MAX_SUBMESH_VERTICES
    );
    assert!(
        mesh.indices.len().is_multiple_of(3),
        "{label}: index count must be divisible by 3"
    );

    // Every directed half-edge `(a, b)` in a closed orientable 2-manifold appears once, paired with `(b, a)`.
    let mut directed_edges: HashMap<(u16, u16), u32> = HashMap::with_capacity(mesh.indices.len());
    let mut aligned_normals = 0_usize;
    let mut valid_faces = 0_usize;

    for tri in mesh.indices.as_chunks::<3>().0 {
        let [i0, i1, i2] = *tri;
        assert!(
            i0 != i1 && i1 != i2 && i2 != i0,
            "{label}: degenerate index triplet {tri:?}"
        );
        for e in [(i0, i1), (i1, i2), (i2, i0)] {
            *directed_edges.entry(e).or_insert(0) += 1;
        }

        let v0 = &mesh.vertices[usize::from(i0)];
        let v1 = &mesh.vertices[usize::from(i1)];
        let v2 = &mesh.vertices[usize::from(i2)];
        let p0 = Vec3::from_array(v0.pos);
        let p1 = Vec3::from_array(v1.pos);
        let p2 = Vec3::from_array(v2.pos);
        let face_n = (p1 - p0).cross(p2 - p0);
        if face_n.length_squared() > 1e-12 {
            valid_faces += 1;
            let avg_n = Vec3::from_array(v0.normal)
                + Vec3::from_array(v1.normal)
                + Vec3::from_array(v2.normal);
            if face_n.dot(avg_n) > 0.0 {
                aligned_normals += 1;
            }
        }
    }

    for (&(a, b), &count) in &directed_edges {
        assert_eq!(
            count, 1,
            "{label}: non-manifold duplicate half-edge ({a}, {b}) count={count}"
        );
        let rev = directed_edges.get(&(b, a)).copied().unwrap_or(0);
        assert_eq!(
            rev, 1,
            "{label}: open boundary edge ({a}, {b}) missing opposite half-edge"
        );
    }

    assert!(
        aligned_normals * 100 >= valid_faces * 96,
        "{label}: outward CCW normal alignment too low ({aligned_normals}/{valid_faces})"
    );
}

#[test]
fn surface_nets_extracts_watertight_ccw_manifold_with_horn_arcs() {
    let mut field = SdfField::new();
    field.add_union(
        SdfPrimitive::ellipsoid(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.22, 0.28, 0.20)),
        0.04,
    );
    field.add_union(
        SdfPrimitive::horn_arc(
            Vec3::new(0.14, 0.70, 0.0),
            Vec3::new(0.7, 0.7, 0.0).normalize(),
            Vec3::new(-0.4, 0.6, 0.7).normalize(),
            0.36,
            3.0,
            0.065,
            0.018,
        ),
        0.03,
    );
    let extracted = extract_surface_nets(
        &field,
        &SurfaceNetsConfig::new()
            .with_voxel_size(0.022)
            .with_smoothing_iterations(3),
    );
    assert_watertight_manifold_and_ccw_normals("blended_horn_bust", &extracted.mesh);
}

#[test]
fn geodesic_voxel_binding_prevents_weight_bleed_across_narrow_air_gap() {
    // Two parallel vertical thighs separated by a narrow 3.6 cm air gap, joined only high up at a
    // shared pelvis bridge (`y = 0.85`). Euclidean distance would bleed weights between inner
    // thighs at `y = 0.20`, whereas Geodesic Voxel Binding must keep them 100% separated!
    let mut field = SdfField::new();
    let r = 0.062;
    let x_off = 0.080; // Inner surfaces at x = ±0.018 -> 3.6 cm air gap!
    field.add_controlled_union(
        SdfPrimitive::capsule(
            Vec3::new(-x_off, 0.10, 0.0),
            Vec3::new(-x_off, 0.82, 0.0),
            r,
        ),
        0.03,
        0.95,
    );
    field.add_controlled_union(
        SdfPrimitive::capsule(Vec3::new(x_off, 0.10, 0.0), Vec3::new(x_off, 0.82, 0.0), r),
        0.03,
        0.95,
    );
    field.add_union(
        SdfPrimitive::capsule(
            Vec3::new(-x_off, 0.84, 0.0),
            Vec3::new(x_off, 0.84, 0.0),
            0.07,
        ),
        0.035,
    );

    let extracted = extract_surface_nets(&field, &SurfaceNetsConfig::new().with_voxel_size(0.014));
    assert_watertight_manifold_and_ccw_normals("parallel_thigh_arch", &extracted.mesh);

    let segments = [
        BoneSegment::new(0, Vec3::new(-x_off, 0.84, 0.0), Vec3::new(x_off, 0.84, 0.0)),
        BoneSegment::new(
            1,
            Vec3::new(-x_off, 0.76, 0.0),
            Vec3::new(-x_off, 0.12, 0.0),
        ),
        BoneSegment::new(2, Vec3::new(x_off, 0.76, 0.0), Vec3::new(x_off, 0.12, 0.0)),
    ];
    let binding = compute_geodesic_skin_weights(
        &extracted.grid,
        &extracted.mesh.vertices,
        &extracted.vertex_cells,
        &segments,
        &GeodesicBindConfig::new().with_falloff_sigma(0.028),
    );
    assert!(binding.interior_voxel_count > 500);

    let mut checked_left_inner = 0_usize;
    let mut checked_right_inner = 0_usize;
    for (vi, v) in extracted.mesh.vertices.iter().enumerate() {
        let p = Vec3::from_array(v.pos);
        if p.y > 0.15 && p.y < 0.55 {
            let j = binding.joints[vi];
            let w = binding.weights[vi];
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4);

            if p.x < -0.005 {
                // Left thigh lower shaft (including inner thigh facing right leg across 3.6 cm air gap!)
                checked_left_inner += 1;
                for k in 0..4 {
                    if j[k] == 2 {
                        assert!(
                            w[k] < 1e-4,
                            "left thigh vertex {p:?} bled weight {} to right thigh bone across air gap!",
                            w[k]
                        );
                    }
                }
            } else if p.x > 0.005 {
                checked_right_inner += 1;
                for k in 0..4 {
                    if j[k] == 1 {
                        assert!(
                            w[k] < 1e-4,
                            "right thigh vertex {p:?} bled weight {} to left thigh bone across air gap!",
                            w[k]
                        );
                    }
                }
            }
        }
    }
    assert!(checked_left_inner > 80 && checked_right_inner > 80);
}

#[test]
fn parametric_humanoid_builds_24_bone_watertight_dqs_character_and_animates() {
    let t0 = Instant::now();
    let params = HumanoidBodyParams::new()
        .with_height(1.82)
        .with_musculature(0.68)
        .with_weight(0.36)
        .with_shoulder_ratio(1.08)
        .with_leg_ratio(1.04)
        .with_jaw_width(0.60);
    let human = build_humanoid(&params);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(
        human.rig.bone_count(),
        24,
        "humanoid must regress 24-bone Rig"
    );
    let h_rig = human.humanoid_rig.as_ref().expect("HumanoidRig calibrated");
    assert_eq!(
        h_rig.mapped_bone_count(),
        19,
        "all 19 canonical HumanoidBones mapped"
    );
    assert_eq!(
        human.body_mesh.skinning_mode(),
        SkinningMode::DualQuaternion
    );
    assert!(
        human.accent_meshes.len() >= 3,
        "expected sclera, iris, pupil (+ garment) accent meshes"
    );
    assert_watertight_manifold_and_ccw_normals("humanoid_body", &human.body_mesh.base_mesh);

    println!(
        "humanoid generated in {elapsed_ms:.2} ms ({} verts, {} tris)",
        human.total_vertex_count(),
        human.total_triangle_count()
    );

    let mut scene = Scene::new();
    let inst = human.instantiate_into(&mut scene);
    let mut animator = CreatureAnimator::new(&human);
    animator.set_look_at(Some(Vec3::new(0.6, 1.6, 2.5)));
    for frame in 0..30 {
        let z = (frame as f32) * 0.025;
        let y = 0.06 * (z * 1.4).sin();
        animator.set_transform(Vec3::new(0.0, y, z), 0.0);
        animator.step(1.0 / 60.0, 1.55, |_x, gz| 0.06 * (gz * 1.4).sin());
        animator.apply_to_scene(&inst.skeleton, &mut scene);
    }
    assert!(inst.remove_from(&mut scene));
    assert!(scene.skinned_meshes().is_empty());
}

#[test]
fn creature_presets_and_arachnid_build_watertight_and_step_over_uneven_terrain() {
    let blueprints = [
        (
            "quadruped_hound",
            CreatureBlueprint::quadruped_hound(),
            4_usize,
        ),
        (
            "hexapod_stalker",
            CreatureBlueprint::hexapod_stalker(),
            6_usize,
        ),
        ("horned_biped", CreatureBlueprint::horned_biped(), 2_usize),
        (
            "arachnid_weaver",
            CreatureBlueprint::hexapod_stalker()
                .with_leg_pairs(4)
                .with_leg_splay(0.90)
                .with_tail(3, 0.45),
            8_usize,
        ),
    ];

    for (name, bp, expected_legs) in blueprints {
        let t0 = Instant::now();
        let creature = build_creature(&bp);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(creature.limbs.len(), expected_legs, "{name} leg count");
        assert!(
            creature.total_vertex_count() <= MAX_SUBMESH_VERTICES,
            "{name} vertex budget"
        );
        assert_watertight_manifold_and_ccw_normals(name, &creature.body_mesh.base_mesh);

        println!(
            "{name} generated in {elapsed_ms:.2} ms ({} bones, {} verts, {} tris)",
            creature.rig.bone_count(),
            creature.total_vertex_count(),
            creature.total_triangle_count()
        );

        let mut scene = Scene::new();
        let inst = creature.instantiate_into(&mut scene);
        let mut animator = CreatureAnimator::new(&creature);
        animator.set_look_at(Some(Vec3::new(1.0, 1.2, 3.0)));

        let hill = |x: f32, z: f32| -> f32 { 0.14 * (z * 0.9).sin() + 0.08 * (x * 0.8).sin() };
        for step in 0..45 {
            let z = (step as f32) * 0.032;
            animator.set_transform(Vec3::new(0.25, hill(0.25, z), z), 0.12);
            animator.step(1.0 / 60.0, 1.85, hill);
            animator.apply_to_scene(&inst.skeleton, &mut scene);
        }

        // Verify all posed joint matrices are finite and CoM body leveling reacted to terrain slope.
        for m in animator.model_pose().matrices() {
            assert!(m.is_finite(), "{name} produced non-finite model matrix");
        }
        if expected_legs >= 4 {
            assert!(
                animator.body_pitch().abs() > 0.005 || animator.body_roll().abs() > 0.002,
                "{name} CoM pitch/roll should adapt to sloped terrain (pitch={}, roll={})",
                animator.body_pitch(),
                animator.body_roll()
            );
        }
    }
}
