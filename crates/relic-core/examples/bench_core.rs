//! Repeatable `--release` CPU micro-benchmark suite for `relic-core` subsystems.
//!
//! Run with:
//! `cargo run -p relic-core --example bench_core --release`

#![forbid(unsafe_code)]

use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, AnimationClip, AnimationMixer, BakeSettings, BoxGeometry, Bvh, Camera,
    CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight, KeyframeTrack, Mesh,
    PlaneGeometry, PointLight, Scene, Skeleton, SkinnedMesh, StandardMaterial, TorusGeometry,
    Transform, bake_lightmaps, sphere_mesh,
};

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
    let stats = measure_us(3, 20, || {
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

fn bench_bake_occluders() {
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
    // 24 x 24 = 576 shadow-casting occluder pillars; bake only the floor + 4 hero blocks!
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

    let settings = BakeSettings::default()
        .with_texels_per_unit(2.0)
        .with_max_atlas_size(256)
        .with_samples(8)
        .with_bounces(1)
        .with_receivers(receivers);

    let mut checksum = 0_u64;
    let stats = measure_us(1, 5, || {
        let bake = bake_lightmaps(black_box(&scene), black_box(&settings));
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &[r, g, b] in bake.texels() {
            for c in [r.to_bits(), g.to_bits(), b.to_bits()] {
                h ^= u64::from(c);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        checksum = black_box(h);
    });
    println!(
        "9. bake_lightmaps (577 occluders, 8 spp, 1 bounce): median {:8.2} ms | p90 {:8.2} ms (checksum={checksum:#018x})",
        stats.median / 1000.0,
        stats.p90 / 1000.0
    );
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
    println!("=== relic-core CPU Micro-Benchmark Suite ===");
    bench_keyed_unchanged_sync();
    let (mut scene_50k, camera_50k, groups_50k) = build_50k_mixed_scene();
    bench_nodemut_move_then_pick_50k(&mut scene_50k, &camera_50k);
    bench_anchor_occlusion_50k(&scene_50k, &camera_50k, &groups_50k);
    bench_subtree_bounds_and_children_50k(&scene_50k, &groups_50k);
    bench_outlined_nodes_5k(&mut scene_50k);
    bench_sah_bvh_build();
    bench_animation_and_skinning();
    bench_bake_occluders();
    bench_sparse_50k_scene_graph_and_tlas_refit(&mut scene_50k, &camera_50k);
}
