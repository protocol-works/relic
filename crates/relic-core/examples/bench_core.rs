//! Repeatable `--release` CPU micro-benchmark suite for `relic-core` subsystems.
//!
//! Run with:
//! `cargo run -p relic-core --example bench_core --release`
//!
//! Pass row numbers to run only those (`-- 1 6 9b`); rows 2-5 and 10 share a scene and run
//! together. Row 12 needs `--features terrain-clipmaps`.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AnimationClip, AnimationMixer, BakeSettings, BoxGeometry, Bvh, Camera,
    CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight, Font, Geometry,
    KeyframeTrack, Mesh, PlaneGeometry, PointLight, Scene, SdfAtlasConfig, SdfFontAtlas, Skeleton,
    SkinnedMesh, StandardMaterial, TorusGeometry, Transform, bake_lightmaps, generate_lightmap_uvs,
    sphere_mesh,
};

#[path = "../src/font/fixture_tests.rs"]
#[expect(
    dead_code,
    reason = "the font builder is shared with the unit tests, which use all of it"
)]
mod font_fixture;

#[derive(Clone, Copy)]
struct Stats {
    median: f64,
    p90: f64,
}

impl Stats {
    fn from_samples(raw: &[f64]) -> Self {
        if raw.is_empty() {
            return Self {
                median: 0.0,
                p90: 0.0,
            };
        }
        let mut sorted = raw.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = if n.is_multiple_of(2) {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        } else {
            sorted[n / 2]
        };
        let p90 = sorted[((n - 1) * 90) / 100];
        Self { median, p90 }
    }
}

fn measure_us(warmup: usize, trials: usize, mut f: impl FnMut()) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    Stats::from_samples(&samples)
}

/// FNV-1a over 32-bit words, to compare results between builds.
fn checksum(words: impl IntoIterator<Item = u32>) -> u64 {
    words.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, word| {
        (h ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn build_50k_mixed_scene() -> (Scene, Camera, Vec<relic_core::NodeId>) {
    let mut scene = Scene::new();
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(600.0, 600.0),
            StandardMaterial::dielectric_hex(0x8a8f99, 0.7),
        )
        .with_cast_shadow(false),
    );
    let geometries = [
        BoxGeometry::new(0.5, 1.4, 0.5),
        CapsuleGeometry::new(0.3, 0.8, 4, 12),
        CylinderGeometry::new(0.3, 0.3, 1.4, 16),
        ConeGeometry::new(0.5, 1.4, 16),
    ];
    let mat = StandardMaterial::dielectric_hex(0xd0d4dc, 0.5);
    let mut groups = Vec::with_capacity(128);
    let root = scene.add_group("props", Transform::IDENTITY);

    for g in 0..128_i32 {
        // Place clusters inside the forward camera frustum so all 64 queried anchors project on-screen.
        let gx = (hash(g, 10) - 0.5) * 44.0;
        let gz = -8.0 - hash(g, 11) * 110.0;
        let grp = scene.add_group_to(root, "cluster", Transform::from_xyz(gx, 0.0, gz));
        for c in 0..4_i32 {
            let idx = (g * 4 + c) as usize;
            scene.add_mesh_to(
                grp,
                Mesh::new(geometries[idx % 4].clone(), mat)
                    .with_xyz(c as f32 * 0.8, 0.7, 0.0)
                    .with_rotation(Quat::from_rotation_y(hash(idx as i32, 3) * TAU)),
            );
        }
        groups.push(grp);
    }

    let remaining = 50_000 - 128 * 4;
    for i in 0..remaining {
        let k = i + 1000;
        let g_idx = ((hash(k, 5) * 4.0) as usize).min(3);
        let tf = Transform::from_xyz((hash(k, 0) - 0.5) * 500.0, 0.7, (hash(k, 2) - 0.5) * 500.0)
            .with_rotation(Quat::from_rotation_y(hash(k, 3) * TAU));
        let id = scene.add_mesh_to(
            root,
            Mesh::new(geometries[g_idx].clone(), mat).with_transform(tf),
        );
        if i == 0 {
            let _ = scene.bind_key("mover_0", id);
        }
    }

    let camera = Camera::perspective(
        Vec3::new(0.0, 14.0, 60.0),
        Vec3::new(0.0, 0.0, -20.0),
        Vec3::Y,
        0.9,
        16.0 / 9.0,
        0.1,
        900.0,
    );
    (scene, camera, groups)
}

fn bench_keyed_unchanged_sync() {
    const COUNT: usize = 5_000;
    let mut scene = Scene::new();
    let geom = BoxGeometry::new(0.5, 1.0, 0.5);
    let mat = StandardMaterial::dielectric_hex(0xc8d0dc, 0.45);
    let placements: Vec<(Vec3, Quat)> = (0..COUNT)
        .map(|i| {
            let k = i as i32;
            (
                Vec3::new((hash(k, 1) - 0.5) * 120.0, 0.5, (hash(k, 2) - 0.5) * 120.0),
                Quat::from_rotation_y(hash(k, 3) * TAU),
            )
        })
        .collect();
    let cam = Camera::perspective(
        Vec3::new(0.0, 10.0, 40.0),
        Vec3::ZERO,
        Vec3::Y,
        0.8,
        16.0 / 9.0,
        0.1,
        400.0,
    );

    let sync_once = |scene: &mut Scene| {
        for (i, &(pos, rot)) in placements.iter().enumerate() {
            scene
                .upsert_mesh(("k", i), geom.clone(), mat)
                .set_position(pos)
                .set_rotation(rot);
        }
        black_box(scene.graph().world_matrices_slice().len());
        black_box(scene.pick_screen(&cam, 640.0, 360.0, 1280.0, 720.0));
    };
    sync_once(&mut scene);

    let stats = measure_us(2, 15, || sync_once(&mut scene));
    println!(
        "1. Keyed unchanged sync (5k meshes + worlds + pick): median {:8.2} us | p90 {:8.2} us",
        stats.median, stats.p90
    );
}

/// Re-states 500 keyed nodes, each with its own shared custom mesh, without changing anything.
fn bench_keyed_unchanged_custom_meshes() {
    const COUNT: usize = 500;
    for (rings, segments) in [(9, 19), (39, 49), (62, 62)] {
        let meshes: Vec<Geometry> = (0..COUNT)
            .map(|_| Geometry::from_shared(Arc::new(sphere_mesh(0.5, rings, segments))))
            .collect();
        let vertices = meshes[0].to_mesh_data().vertices.len();
        let mat = StandardMaterial::dielectric_hex(0xc8d0dc, 0.45);
        let mut scene = Scene::new();
        let sync_once = |scene: &mut Scene| {
            for (i, geometry) in meshes.iter().enumerate() {
                scene.upsert_mesh(("custom", i), geometry.clone(), mat);
            }
        };
        sync_once(&mut scene);
        let stats = measure_us(3, 40, || sync_once(&mut scene));
        println!(
            "1b. Keyed unchanged sync (500 x {vertices:4}-vertex meshes): median {:8.3} us/mesh | p90 {:8.3} us/mesh",
            stats.median / COUNT as f64,
            stats.p90 / COUNT as f64
        );
    }
}

fn bench_nodemut_move_then_pick_50k(scene: &mut Scene, camera: &Camera) {
    // Build initial TLAS, then mutate 1 node through NodeMut::set_xyz (exposes stale-OnceLock cliff).
    let _ = scene.pick_screen(camera, 640.0, 360.0, 1280.0, 720.0);
    if let Some(mut mover) = scene.node_mut("mover_0") {
        mover.set_xyz(1.25, 0.75, -3.5);
    }

    const RAYS: usize = 500;
    let mut hits = 0_usize;
    let stats = measure_us(2, 12, || {
        let mut h = 0_usize;
        for i in 0..RAYS {
            let sx = hash(i as i32, 20) * 2560.0;
            let sy = hash(i as i32, 21) * 1440.0;
            if scene
                .pick_screen(black_box(camera), sx, sy, 2560.0, 1440.0)
                .is_some()
            {
                h += 1;
            }
        }
        hits = black_box(h);
    });
    println!(
        "2. 50k pick_screen after NodeMut::set_xyz         : median {:8.3} us/ray | p90 {:8.3} us/ray (hits={hits}/{RAYS})",
        stats.median / RAYS as f64,
        stats.p90 / RAYS as f64
    );
}

fn bench_anchor_occlusion_50k(scene: &Scene, camera: &Camera, groups: &[relic_core::NodeId]) {
    let targets = &groups[..64];
    let mut occluded = 0_usize;
    let stats = measure_us(2, 12, || {
        let mut occ = 0_usize;
        for &node in targets {
            if let Some(proj) =
                scene.project_node_anchor(black_box(camera), node, Vec3::Y * 1.6, 1280.0, 720.0)
                && proj.occluded
            {
                occ += 1;
            }
        }
        occluded = black_box(occ);
    });
    println!(
        "3. 50k project_node_anchor occlusion (64 anchors) : median {:8.2} us/anchor | p90 {:8.2} us/anchor (occ={occluded}/64)",
        stats.median / 64.0,
        stats.p90 / 64.0
    );
}

fn bench_subtree_bounds_and_children_50k(scene: &Scene, groups: &[relic_core::NodeId]) {
    let query_groups = &groups[..64];
    let mut valid_aabbs = 0_usize;
    let mut child_sum = 0_usize;
    let stats = measure_us(2, 12, || {
        let mut aabbs = 0_usize;
        let mut csum = 0_usize;
        for &grp in query_groups {
            if scene.node_world_aabb(black_box(grp)).is_some() {
                aabbs += 1;
            }
            csum += scene.graph().children(black_box(grp)).count();
        }
        valid_aabbs = black_box(aabbs);
        child_sum = black_box(csum);
    });
    println!(
        "4. 50k group node_world_aabb + children (64 grps) : median {:8.2} us/grp | p90 {:8.2} us/grp (aabbs={valid_aabbs}, kids={child_sum})",
        stats.median / 64.0,
        stats.p90 / 64.0
    );

    let mut cloned = scene.clone();
    let t0 = Instant::now();
    let mut removed = 0_usize;
    for &grp in &groups[..64] {
        if cloned.remove_node(grp) {
            removed += 1;
        }
    }
    let remove_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    println!(
        "4b. 50k remove_node (64 4-child groups)           : {:8.2} us total ({:6.2} us/grp, removed={removed})",
        remove_us,
        remove_us / 64.0
    );
}

fn bench_outlined_nodes_5k(scene: &mut Scene) {
    let all_nodes: Vec<relic_core::NodeId> = scene.meshes().iter().map(|m| m.node).collect();
    let selected: Vec<relic_core::NodeId> = all_nodes.iter().take(5_000).copied().collect();
    let mut count = 0_usize;
    let stats = measure_us(2, 12, || {
        scene.set_outlined_nodes(selected.iter().copied());
        let mut c = 0_usize;
        for &nid in &all_nodes {
            if scene.is_outlined(nid) {
                c += 1;
            }
        }
        count = black_box(c);
    });
    scene.clear_outlined_nodes();
    println!(
        "5. Outlined 5k set + 50k is_outlined queries      : median {:8.2} us | p90 {:8.2} us (outlined={count})",
        stats.median, stats.p90
    );
}

fn bench_sah_bvh_build() {
    let mesh = TorusGeometry::new(1.05, 0.36, 64, 80).to_mesh_data();
    let mut leaves = 0_usize;
    let stats = measure_us(10, 200, || {
        let bvh = Bvh::build(black_box(&mesh.vertices), black_box(&mesh.indices));
        leaves = black_box(bvh.stats().leaf_count);
    });
    println!(
        "6. 12-bin SAH Bvh::build + QBVH (10,240 tris)     : median {:8.2} us | p90 {:8.2} us (leaves={leaves})",
        stats.median, stats.p90
    );
}

fn bench_animation_and_skinning() {
    const BONES: usize = 64;
    let mut scene = Scene::new();
    let mut joints = Vec::with_capacity(BONES);
    let mut parent = None;
    for b in 0..BONES {
        let tf = Transform::from_xyz(0.0, if b == 0 { 0.0 } else { 0.15 }, 0.0);
        let id = match parent {
            None => scene.add_group("b0", tf),
            Some(p) => scene.add_group_to(p, "b", tf),
        };
        joints.push(id);
        parent = Some(id);
    }
    let bind_worlds = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(joints.clone(), &bind_worlds);

    // 64 x 64 sphere => 4,225 vertices, 8,192 triangles.
    let base_mesh = sphere_mesh(1.2, 64, 64);
    let v_count = base_mesh.vertices.len();
    let skin_joints: Vec<[u16; 4]> = (0..v_count)
        .map(|i| {
            let b0 = (i % BONES) as u16;
            let b1 = ((i + 1) % BONES) as u16;
            [b0, b1, 0, 0]
        })
        .collect();
    let skin_weights: Vec<[f32; 4]> = (0..v_count)
        .map(|i| {
            if i % 4 == 0 {
                [0.7, 0.3, 0.0, 0.0]
            } else {
                [1.0, 0.0, 0.0, 0.0]
            }
        })
        .collect();
    let skinned_node = scene.add_skinned_mesh(SkinnedMesh::new(
        base_mesh,
        skin_joints,
        skin_weights,
        skeleton,
        StandardMaterial::gold(),
    ));

    let times: Vec<f32> = (0..=16).map(|k| k as f32 * 0.125).collect();
    let mut tracks_a = Vec::with_capacity(BONES * 3);
    let mut tracks_b = Vec::with_capacity(BONES * 3);
    for (bi, &bone) in joints.iter().enumerate() {
        let pos_a: Vec<Vec3> = times
            .iter()
            .map(|&t| Vec3::new((t + bi as f32 * 0.1).sin() * 0.02, 0.15, 0.0))
            .collect();
        let rot_a: Vec<Quat> = times
            .iter()
            .map(|&t| Quat::from_rotation_z((t * 2.0 + bi as f32 * 0.2).sin() * 0.08))
            .collect();
        let scl_a: Vec<Vec3> = times.iter().map(|_| Vec3::ONE).collect();
        tracks_a.push(KeyframeTrack::translation(bone, times.clone(), pos_a));
        tracks_a.push(KeyframeTrack::rotation(bone, times.clone(), rot_a));
        tracks_a.push(KeyframeTrack::scale(bone, times.clone(), scl_a.clone()));

        let pos_b: Vec<Vec3> = times
            .iter()
            .map(|&t| Vec3::new(0.0, 0.15, (t + bi as f32 * 0.1).cos() * 0.02))
            .collect();
        let rot_b: Vec<Quat> = times
            .iter()
            .map(|&t| Quat::from_rotation_x((t * 2.0 + bi as f32 * 0.15).cos() * 0.08))
            .collect();
        tracks_b.push(KeyframeTrack::translation(bone, times.clone(), pos_b));
        tracks_b.push(KeyframeTrack::rotation(bone, times.clone(), rot_b));
        tracks_b.push(KeyframeTrack::scale(bone, times.clone(), scl_a));
    }

    let mut mixer = AnimationMixer::new();
    let clip_a = mixer.add_clip(AnimationClip::new("a", tracks_a));
    let clip_b = mixer.add_clip(AnimationClip::new("b", tracks_b));
    let act_a = mixer.play(clip_a);
    let act_b = mixer.play(clip_b);
    if let Some(a) = mixer.action_mut(act_a) {
        a.set_weight(0.6);
    }
    if let Some(b) = mixer.action_mut(act_b) {
        b.set_weight(0.4);
    }

    let anim_stats = measure_us(10, 80, || {
        mixer.update(black_box(1.0 / 60.0), &mut scene);
        black_box(scene.graph().world_matrices_slice().len());
    });
    println!(
        "7. AnimationMixer 64-bone 2-clip blend (384 trks) : median {:8.2} us/step | p90 {:8.2} us/step",
        anim_stats.median, anim_stats.p90
    );

    let worlds = scene.graph().world_matrices();
    let skinned = scene
        .skinned_mesh(skinned_node)
        .cloned()
        .unwrap_or_else(|| {
            panic!("skinned_node missing");
        });
    let mut out_verts = Vec::with_capacity(v_count);
    let skin_stats = measure_us(5, 40, || {
        skinned.evaluate_deformed_world_vertices(black_box(&worlds), &mut out_verts);
        black_box(out_verts.len());
    });
    println!(
        "8. SkinnedMesh CPU deform ({v_count} verts, 64 bones): median {:8.2} us | p90 {:8.2} us",
        skin_stats.median, skin_stats.p90
    );
}

/// A floor under 24 x 24 shadow-casting pillars, and the floor plus four pillars to bake.
fn pillar_scene() -> (Scene, Vec<relic_core::NodeId>) {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xdde8ff, 0.15));
    scene.directional_light = DirectionalLight::new(Vec3::new(-0.4, 0.85, 0.35), 1.6);
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 4.0, 0.0),
        0xffc07a,
        4.0,
        22.0,
    ));

    let floor = scene.add_mesh(Mesh::new(
        PlaneGeometry::new(36.0, 36.0),
        StandardMaterial::dielectric_hex(0x9aa3b2, 0.8),
    ));
    let pillar_mat = StandardMaterial::dielectric_hex(0xc48f65, 0.65);
    let pillar_geom = BoxGeometry::new(0.45, 2.2, 0.45);
    let mut receivers = vec![floor];
    for z in 0..24_i32 {
        for x in 0..24_i32 {
            let px = (x as f32 - 11.5) * 1.4;
            let pz = (z as f32 - 11.5) * 1.4;
            let id =
                scene.add_mesh(Mesh::new(pillar_geom.clone(), pillar_mat).with_xyz(px, 1.1, pz));
            if (10..=11).contains(&x) && (10..=11).contains(&z) {
                receivers.push(id);
            }
        }
    }

    (scene, receivers)
}

fn measure_bake(label: &str, trials: usize, scene: &Scene, settings: &BakeSettings) {
    let (mut hash, mut side) = (0_u64, 0);
    let stats = measure_us(1, trials, || {
        let bake = bake_lightmaps(black_box(scene), black_box(settings));
        side = bake.width();
        hash = checksum(bake.texels().iter().flatten().map(|c| c.to_bits()));
    });
    println!(
        "{label}: median {:8.2} ms | p90 {:8.2} ms (atlas={side}, checksum={hash:#018x})",
        stats.median / 1000.0,
        stats.p90 / 1000.0
    );
}

fn bench_bake_occluders() {
    let (scene, receivers) = pillar_scene();
    let settings = BakeSettings::default()
        .with_texels_per_unit(2.0)
        .with_max_atlas_size(256)
        .with_samples(8)
        .with_bounces(1)
        .with_receivers(receivers);
    measure_bake(
        "9. bake_lightmaps (577 occluders, 8 spp, 1 bounce)",
        9,
        &scene,
        &settings,
    );
}

fn bench_bake_large() {
    let (scene, receivers) = pillar_scene();
    let settings = BakeSettings::default()
        .with_texels_per_unit(12.0)
        .with_max_atlas_size(512)
        .with_samples(64)
        .with_bounces(2)
        .with_receivers(receivers);
    measure_bake(
        "9b. bake_lightmaps (512 atlas, 64 spp, 2 bounces) ",
        3,
        &scene,
        &settings,
    );
}

/// Few texels over many dense occluders: building the occluders' BVHs dominates.
fn bench_bake_dense_occluders() {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xdde8ff, 0.4));
    let mat = StandardMaterial::dielectric_hex(0x9aa3b2, 0.8);
    let floor = scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), mat));
    for i in 0..48_i32 {
        let at = Vec3::new((i % 7) as f32 - 3.0, 0.5, (i / 7) as f32 - 3.0) * 1.6;
        scene.add_mesh(
            Mesh::new(TorusGeometry::new(0.5, 0.2, 48, 64), mat).with_xyz(at.x, at.y, at.z),
        );
    }
    let settings = BakeSettings::default()
        .with_texels_per_unit(2.0)
        .with_samples(4)
        .with_bounces(0)
        .with_receivers([floor]);
    measure_bake(
        "9c. bake_lightmaps (48 x 6,144-triangle occluders)",
        7,
        &scene,
        &settings,
    );
}

/// An atlas far too small for the requested density, so the layout is retried many times.
fn bench_generate_lightmap_uvs() {
    let mut scene = Scene::new();
    let mat = StandardMaterial::dielectric_hex(0x9aa3b2, 0.8);
    for i in 0..24_i32 {
        let geometry = match i % 3 {
            0 => TorusGeometry::new(0.8, 0.3, 40, 64),
            1 => Geometry::custom(sphere_mesh(0.9, 48, 64)),
            _ => CapsuleGeometry::new(0.5, 1.2, 24, 64),
        };
        scene.add_mesh(Mesh::new(geometry, mat).with_xyz(i as f32 * 2.5, 0.0, 0.0));
    }
    let settings = BakeSettings::default()
        .with_texels_per_unit(48.0)
        .with_max_atlas_size(512);
    let mut hash = 0_u64;
    let mut samples = Vec::new();
    for _ in 0..7 {
        let mut copy = scene.clone();
        let t0 = Instant::now();
        let replaced = generate_lightmap_uvs(&mut copy, black_box(&settings));
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(replaced.len(), 24);
        hash = checksum(copy.meshes().iter().flat_map(|entry| {
            let mesh = entry.geometry.to_mesh_data();
            let uvs = mesh.lightmap_uvs.iter().flatten().map(|c| c.to_bits());
            let positions = mesh.vertices.iter().flat_map(|v| v.pos.map(f32::to_bits));
            uvs.chain(positions)
                .chain(mesh.indices.iter().map(|&i| u32::from(i)))
                .collect::<Vec<u32>>()
        }));
    }
    let stats = Stats::from_samples(&samples);
    println!(
        "9d. generate_lightmap_uvs (24 meshes, tiny atlas) : median {:8.2} ms | p90 {:8.2} ms (checksum={hash:#018x})",
        stats.median, stats.p90
    );
}

/// A font whose 94 printable ASCII glyphs are lumpy rings of 20 quadratic curves each.
fn curved_ascii_font() -> Option<Font> {
    let ring = |glyph: i32, radius: f32, points: i32, clockwise: bool| {
        (0..points)
            .map(|i| {
                let turn = i as f32 / points as f32 * if clockwise { -TAU } else { TAU };
                let r = radius * (0.8 + 0.4 * hash(glyph * 64 + i, 7));
                let at = |centre: f32, unit: f32| (centre + r * unit) as i16;
                (at(320.0, turn.cos()), at(360.0, turn.sin()), false)
            })
            .collect::<Vec<_>>()
    };
    let mut font = font_fixture::fixture_builder();
    font.glyphs.truncate(1);
    font.chars.clear();
    font.kerning.clear();
    for (i, ch) in ('!'..='~').enumerate() {
        let glyph = i as i32 + 1;
        font.glyphs.push((
            font_fixture::TestGlyph::Simple(vec![
                ring(glyph, 300.0, 12, true),
                ring(-glyph, 130.0, 8, false),
            ]),
            700,
        ));
        font.chars.push((ch, glyph as u16));
    }
    Font::from_bytes(font.build()).ok()
}

fn bench_sdf_atlas() {
    let Some(font) = curved_ascii_font() else {
        println!("11. SdfFontAtlas: the generated font did not parse");
        return;
    };
    let small = SdfAtlasConfig::default().with_em_px(16).with_spread_px(2);
    for (label, chars, config, trials) in [
        (
            "11. SdfFontAtlas::ascii (94 glyphs, defaults)     ",
            '!'..='~',
            SdfAtlasConfig::default(),
            15,
        ),
        (
            "11b. SdfFontAtlas::build (5 glyphs, defaults)     ",
            'A'..='E',
            SdfAtlasConfig::default(),
            40,
        ),
        (
            "11c. SdfFontAtlas::build (5 glyphs, 16 px)        ",
            'A'..='E',
            small,
            200,
        ),
    ] {
        let mut hash = 0_u64;
        let stats = measure_us(2, trials, || {
            let atlas = SdfFontAtlas::build(black_box(&font), chars.clone(), &config);
            hash = checksum(atlas.texture().rgba().iter().map(|&byte| u32::from(byte)));
        });
        println!(
            "{label}: median {:8.3} ms | p90 {:8.3} ms (checksum={hash:#018x})",
            stats.median / 1000.0,
            stats.p90 / 1000.0
        );
    }
}

#[cfg(feature = "terrain-clipmaps")]
fn bench_heightfield() {
    use relic_core::terrain::HeightField;
    for (row, size, trials) in [("12. ", 512, 15), ("12b.", 32, 200)] {
        let mut hash = 0_u64;
        let stats = measure_us(2, trials, || {
            let field = HeightField::procedural(black_box(size), black_box(104_729));
            hash = checksum(field.samples().iter().map(|h| h.to_bits()));
        });
        println!(
            "{row} HeightField::procedural({size:3})                  : median {:8.3} ms | p90 {:8.3} ms (checksum={hash:#018x})",
            stats.median / 1000.0,
            stats.p90 / 1000.0
        );
    }
}

fn bench_sparse_50k_scene_graph_and_tlas_refit(scene: &mut Scene, camera: &Camera) {
    // Pick 10 spread-out leaf mesh nodes in the 50,000-node scene and mutate them each frame.
    let movers: Vec<relic_core::NodeId> = scene
        .meshes()
        .iter()
        .skip(600)
        .step_by(4_000)
        .take(10)
        .map(|m| m.node)
        .collect();
    // Warm up world matrices and TLAS once.
    let _ = scene.graph().world_matrices_slice();
    let _ = scene.pick_screen(camera, 640.0, 360.0, 1280.0, 720.0);

    let mut frame = 0_u32;
    let worlds_stats = measure_us(5, 60, || {
        frame = frame.wrapping_add(1);
        let offset = (frame as f32) * 0.01;
        for (i, &nid) in movers.iter().enumerate() {
            if let Some(tf) = scene.transform_mut(nid) {
                tf.position.y = 0.7 + offset + (i as f32) * 0.001;
            }
        }
        black_box(scene.graph().world_matrices_slice().len());
    });
    println!(
        "10. 50k SceneGraph sparse update (10/50k nodes)   : median {:8.2} us | p90 {:8.2} us",
        worlds_stats.median, worlds_stats.p90
    );

    let tlas_stats = measure_us(3, 30, || {
        frame = frame.wrapping_add(1);
        let offset = (frame as f32) * 0.01;
        for (i, &nid) in movers.iter().enumerate() {
            if let Some(tf) = scene.transform_mut(nid) {
                tf.position.y = 0.7 + offset + (i as f32) * 0.001;
            }
        }
        black_box(scene.pick_screen(camera, 640.0, 360.0, 1280.0, 720.0));
    });
    println!(
        "10b. 50k sparse move (10 nodes) + worlds + pick   : median {:8.2} us | p90 {:8.2} us",
        tlas_stats.median, tlas_stats.p90
    );
}

fn main() {
    let rows: Vec<String> = std::env::args().skip(1).collect();
    let wants = |row: &str| rows.is_empty() || rows.iter().any(|wanted| wanted == row);
    println!("=== relic-core CPU Micro-Benchmark Suite ===");
    if wants("1") {
        bench_keyed_unchanged_sync();
    }
    if wants("1b") {
        bench_keyed_unchanged_custom_meshes();
    }
    let mut large = ["2", "3", "4", "5", "10"]
        .iter()
        .any(|row| wants(row))
        .then(build_50k_mixed_scene);
    if let Some((scene, camera, groups)) = &mut large {
        bench_nodemut_move_then_pick_50k(scene, camera);
        bench_anchor_occlusion_50k(scene, camera, groups);
        bench_subtree_bounds_and_children_50k(scene, groups);
        bench_outlined_nodes_5k(scene);
    }
    if wants("6") {
        bench_sah_bvh_build();
    }
    if wants("7") || wants("8") {
        bench_animation_and_skinning();
    }
    for (row, bench) in [
        ("9", bench_bake_occluders as fn()),
        ("9b", bench_bake_large),
        ("9c", bench_bake_dense_occluders),
        ("9d", bench_generate_lightmap_uvs),
    ] {
        if wants(row) {
            bench();
        }
    }
    if let Some((scene, camera, _)) = &mut large {
        bench_sparse_50k_scene_graph_and_tlas_refit(scene, camera);
    }
    if wants("11") {
        bench_sdf_atlas();
    }
    #[cfg(feature = "terrain-clipmaps")]
    if wants("12") {
        bench_heightfield();
    }
}
