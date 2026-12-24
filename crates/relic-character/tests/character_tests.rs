//! Integration & property tests for `relic-character`:
//! - Closed watertight 2-manifold edge pairing & outward CCW normals on Dual Surface Nets meshes
//! - Geodesic Voxel Binding strict air-gap separation (zero bleed across narrow parallel limbs)
//! - `HumanoidBodyParams` rig with fingers, toes and eyes, clothing, and `CreatureAnimator` stepping
//! - All `CreatureBlueprint` presets (`quadruped_hound`, `hexapod_stalker`, `horned_biped`) + 8-leg arachnid
//! - The `<= 65,535` vertex budget of one submesh

use std::collections::HashMap;
use std::time::Instant;

use glam::Vec3;
use relic_anim::{Finger, Side};
use relic_character::{
    BoneSegment, CreatureAnimator, CreatureBlueprint, GeneratedCharacter, GeodesicBindConfig,
    HairStyle, HumanoidBodyParams, SdfField, SdfPrimitive, SurfaceNetsConfig, build_creature,
    build_humanoid, compute_geodesic_skin_weights, extract_surface_nets,
};
use relic_core::{MAX_SKIN_JOINTS, MAX_SUBMESH_VERTICES, MeshData, Scene, SkinningMode, Vertex};

fn assert_watertight_manifold_and_ccw_normals(label: &str, mesh: &MeshData) {
    assert_manifold_and_ccw_normals(label, mesh, |_| false);
}

/// Like [`assert_watertight_manifold_and_ccw_normals`], but the surface may end at vertices that
/// `may_open` accepts.
fn assert_manifold_and_ccw_normals(
    label: &str,
    mesh: &MeshData,
    may_open: impl Fn(&Vertex) -> bool,
) {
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
        let closed = directed_edges.contains_key(&(b, a));
        assert!(
            closed
                || [a, b]
                    .iter()
                    .all(|&i| may_open(&mesh.vertices[usize::from(i)])),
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
fn parametric_humanoid_builds_a_watertight_fully_mapped_character_and_animates() {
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
        56,
        "body, eyes, toes and all finger joints"
    );
    assert!(human.rig.bone_count() <= MAX_SKIN_JOINTS);
    let h_rig = human.humanoid_rig.as_ref().expect("HumanoidRig calibrated");
    assert_eq!(
        h_rig.mapped_bone_count(),
        19,
        "all 19 canonical HumanoidBones mapped"
    );
    for side in Side::ALL {
        assert!(h_rig.toe(side).is_some() && h_rig.eye(side).is_some());
        assert!(h_rig.clavicle(side).is_some());
        for finger in Finger::ALL {
            assert!((0..3).all(|joint| h_rig.finger(side, finger, joint).is_some()));
        }
    }
    assert_eq!(
        human.body_mesh.skinning_mode(),
        SkinningMode::DualQuaternion
    );
    assert!(
        human.accent_meshes.len() >= 3,
        "expected eyes, hair and clothes"
    );
    // The skin may only be missing where cloth lies right over it.
    let cloth: Vec<Vec3> = human
        .accent_meshes
        .iter()
        .filter(|m| m.name.starts_with("humanoid_top") || m.name.starts_with("humanoid_bottom"))
        .flat_map(|m| &m.base_mesh.vertices)
        .map(|v| Vec3::from_array(v.pos))
        .collect();
    assert_manifold_and_ccw_normals("humanoid_body", &human.body_mesh.base_mesh, |v| {
        let (p, n) = (Vec3::from_array(v.pos), Vec3::from_array(v.normal));
        cloth.iter().any(|c| {
            let above = (*c - p).dot(n);
            (0.0..0.06).contains(&above) && (*c - p - n * above).length() < 0.02
        })
    });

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

/// A coarser grid builds faster and has the same shape.
fn quick(params: HumanoidBodyParams) -> GeneratedCharacter {
    build_humanoid(&params.with_voxel_size(0.014))
}

/// Height of the highest vertex, and widest extent in x at heights `from..to`.
fn silhouette(character: &GeneratedCharacter, from: f32, to: f32) -> (f32, f32) {
    let points = || {
        let mesh = &character.body_mesh.base_mesh;
        mesh.vertices.iter().map(|v| Vec3::from_array(v.pos))
    };
    let top = points().map(|p| p.y).fold(0.0, f32::max);
    let wide = points()
        .filter(|p| (from..to).contains(&p.y) && p.x.abs() < 0.28)
        .map(|p| p.x.abs())
        .fold(0.0, f32::max);
    (top, wide)
}

#[test]
fn body_parameters_change_what_they_name() {
    let base = HumanoidBodyParams::new();
    let (tall, _) = silhouette(&quick(base.with_height(1.95)), 0.0, 1.0);
    let (short, _) = silhouette(&quick(base.with_height(1.55)), 0.0, 1.0);
    assert!(
        (tall - 1.95).abs() < 0.04,
        "height includes the skull: {tall}"
    );
    assert!((short - 1.55).abs() < 0.04, "{short}");

    let waist = |weight: f32| silhouette(&quick(base.with_weight(weight)), 1.05, 1.12).1;
    assert!(waist(0.9) > waist(0.1) + 0.02, "weight widens the waist");
}

#[test]
fn random_people_are_reproducible_dressed_adults() {
    for seed in 0..64 {
        let params = HumanoidBodyParams::random(seed);
        assert_eq!(params, HumanoidBodyParams::random(seed));
        assert!((18.0..=90.0).contains(&params.age), "{}", params.age);
        assert!((1.40..=2.10).contains(&params.height));
    }
    assert_ne!(HumanoidBodyParams::random(1), HumanoidBodyParams::random(2));

    let person = quick(HumanoidBodyParams::random(3));
    let again = quick(HumanoidBodyParams::random(3));
    assert_eq!(
        person.body_mesh.base_mesh.vertices.len(),
        again.body_mesh.base_mesh.vertices.len()
    );
    let names: Vec<&str> = person
        .accent_meshes
        .iter()
        .map(|m| m.name.as_str())
        .collect();
    for garment in ["humanoid_top", "humanoid_bottom"] {
        assert!(names.contains(&garment), "{garment} missing in {names:?}");
    }
    assert_eq!(person.accent_meshes.len(), person.accent_maps.len());
    assert!(person.body_maps.color.is_some());
}

#[test]
fn shoulders_join_the_trunk_without_a_crevice() {
    // Slim people of both sexes: a thin arm barely reaches the trunk.
    for seed in [2, 5, 9, 28] {
        let mut params = HumanoidBodyParams::random(seed);
        params.musculature = 0.1;
        params.weight = 0.2;
        let person = build_humanoid(&params);
        let mesh = &person.body_mesh.base_mesh;
        let shoulder = person.rig.bone_index("r_upper_arm").expect("arm");
        let shoulder = person.rig.bind_model_matrix(shoulder).w_axis.truncate();
        let reach = 0.05 * params.height;
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| &mesh.vertices[usize::from(i)]);
            let [pa, pb, pc] = [a, b, c].map(|v| Vec3::from_array(v.pos));
            let mid = (pa + pb + pc) / 3.0;
            // The upper side only: the armpit below is a real fold.
            if mid.distance(shoulder) > reach || mid.y < shoulder.y {
                continue;
            }
            let facet = (pb - pa).cross(pc - pa).normalize_or_zero();
            let normal = Vec3::from_array(a.normal);
            assert!(facet.dot(normal) > 0.2, "seed {seed}: fold at {mid}");
        }
    }
}

#[test]
fn replacing_a_character_reuses_its_textures() {
    let mut scene = Scene::new();
    let someone = quick(HumanoidBodyParams::random(1));
    let bald = quick(HumanoidBodyParams::new().with_hair(HairStyle::Bald, 0));
    let mut instance = someone.instantiate_into(&mut scene);
    let count = scene.textures().len();
    for character in [&bald, &someone, &bald, &someone] {
        instance = character.replace_in(&mut scene, instance);
        assert_eq!(
            scene.skinned_meshes().len(),
            1 + character.accent_meshes.len()
        );
    }
    assert_eq!(scene.textures().len(), count);
}
