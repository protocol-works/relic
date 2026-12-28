//! Benchmarks 8 and 9: a `50,000`-prop scatter as one `InstancedMesh` or `BatchedMesh` node or as
//! one `Mesh` node per prop.

use super::*;
use relic_core::BlendMode;

pub(crate) const SCATTER_COUNT: usize = 50_000;
pub(crate) const SCATTER_PICKS: usize = 2_000;

/// What changes in the scatter between frames.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScatterMotion {
    Still,
    /// Every prop bobs: all instances are rewritten, or every mesh node is moved.
    EveryProp,
    /// The parent of the props slides: no instance is rewritten.
    Parent,
}

/// Applies `motion` to the scatter under `root` for `frame`.
pub(crate) fn animate_scatter(
    scene: &mut Scene,
    root: NodeId,
    motion: ScatterMotion,
    frame: usize,
) {
    let t = frame as f32 * 0.1;
    let lift = |i: usize| 0.7 + 0.3 * (t + i as f32 * 0.37).sin();
    match motion {
        ScatterMotion::Still => {}
        ScatterMotion::Parent => {
            if let Some(transform) = scene.transform_mut(root) {
                transform.position.x = t.sin();
            }
        }
        ScatterMotion::EveryProp => {
            if let Some(mesh) = scene.instanced_mesh_mut(root) {
                mesh.update_matrices(|i, matrix| matrix.w_axis.y = lift(i));
                return;
            }
            if let Some(batch) = scene.batched_mesh_mut(root) {
                for i in 0..batch.instance_count() {
                    if let Some(mut matrix) = batch.matrix_at(i) {
                        matrix.w_axis.y = lift(i);
                        batch.set_matrix_at(i, matrix);
                    }
                }
                return;
            }
            let props: Vec<NodeId> = scene.meshes().iter().skip(1).map(|m| m.node).collect();
            for (i, node) in props.into_iter().enumerate() {
                if let Some(transform) = scene.transform_mut(node) {
                    transform.position.y = lift(i);
                }
            }
        }
    }
}

/// How [`scatter_scene`] holds its props.
#[derive(Clone, Copy)]
pub(crate) enum Scatter {
    /// Boxes in one [`InstancedMesh`] node.
    Instanced,
    /// Four geometries in one [`BatchedMesh`] node.
    Batched,
    /// One [`Mesh`] node per prop under a group: boxes, or the four geometries when `mixed`.
    Meshes { mixed: bool },
}

/// `SCATTER_COUNT` props over a lit, shadowed floor, held as `scatter` says, with a camera
/// standing in the field. Returns the node that holds the props.
pub(crate) fn scatter_scene(scatter: Scatter) -> (Scene, Camera, NodeId) {
    let mut scene = Scene::new().with_directional_light(
        DirectionalLight::new(Vec3::new(-0.5, 0.8, 0.3), 1.2).with_cast_shadow(true),
    );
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
    let geometry_of = |i: usize| ((hash(i as i32, 5) * 4.0) as usize).min(3);
    let material = StandardMaterial::dielectric_hex(0xd0d4dc, 0.5);
    let placement = |i: usize| {
        let k = i as i32;
        Transform::from_xyz((hash(k, 0) - 0.5) * 500.0, 0.7, (hash(k, 2) - 0.5) * 500.0)
            .with_rotation(Quat::from_rotation_y(hash(k, 3) * TAU))
    };
    let root = match scatter {
        Scatter::Instanced => scene.add_instanced_mesh(InstancedMesh::from_transforms(
            geometries[0].clone(),
            material,
            (0..SCATTER_COUNT).map(placement),
        )),
        Scatter::Batched => {
            let mut batch = BatchedMesh::from_geometries(geometries, material);
            for i in 0..SCATTER_COUNT {
                batch.add_instance(geometry_of(i) as u32, placement(i).local_matrix());
            }
            scene.add_batched_mesh(batch)
        }
        Scatter::Meshes { mixed } => {
            let group = scene.add_group("props", Transform::IDENTITY);
            for i in 0..SCATTER_COUNT {
                let geometry = &geometries[if mixed { geometry_of(i) } else { 0 }];
                scene.add_mesh_to(
                    group,
                    Mesh::new(geometry.clone(), material).with_transform(placement(i)),
                );
            }
            group
        }
    };
    let camera = Camera::perspective(
        Vec3::new(0.0, 14.0, 60.0),
        Vec3::new(0.0, 0.0, -20.0),
        Vec3::Y,
        0.9,
        RETINA_WIDTH as f32 / RETINA_HEIGHT as f32,
        0.1,
        900.0,
    );
    (scene, camera, root)
}

/// Pillars of [`fading_scene`].
pub(crate) const FADING_COUNT: usize = 20_000;

/// A dense field of half-faded pillars with two levels of detail in one [`InstancedMesh`], which hide
/// one another if they write depth and show through one another if not.
pub(crate) fn fading_scene(depth_write: bool) -> (Scene, Camera) {
    let mut scene =
        Scene::new().with_directional_light(DirectionalLight::new(Vec3::new(-0.5, 0.8, 0.3), 1.2));
    let mut material = StandardMaterial::dielectric_hex(0xd0d4dc, 0.5);
    material.opacity = 0.5;
    material.blend_mode = BlendMode::Alpha;
    material.depth_write = depth_write;
    let at = (0..FADING_COUNT).map(|i| {
        let k = i as i32;
        Transform::from_xyz((hash(k, 0) - 0.5) * 160.0, 1.0, (hash(k, 2) - 0.5) * 160.0)
            .with_rotation(Quat::from_rotation_y(hash(k, 3) * TAU))
    });
    scene.add_instanced_mesh(
        InstancedMesh::from_transforms(CapsuleGeometry::new(0.3, 1.4, 8, 24), material, at)
            .with_lod_level(30.0, CapsuleGeometry::new(0.3, 1.4, 3, 8)),
    );
    let camera = Camera::perspective(
        Vec3::new(0.0, 3.0, 80.0),
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::Y,
        0.9,
        RETINA_WIDTH as f32 / RETINA_HEIGHT as f32,
        0.1,
        300.0,
    );
    (scene, camera)
}

/// Time of one `Scene::pick_screen` over a grid of screen positions, and how many rays hit.
pub(crate) fn bench_scatter_pick(scene: &Scene, camera: &Camera) -> (Stats, usize) {
    let (width, height) = (RETINA_WIDTH as f32, RETINA_HEIGHT as f32);
    let pick = |i: usize| {
        let (sx, sy) = (hash(i as i32, 20) * width, hash(i as i32, 21) * height);
        scene.pick_screen(black_box(camera), sx, sy, width, height)
    };
    let mut hits = 0;
    let mut us_per_ray = Vec::with_capacity(BVH_SAMPLE_PASSES);
    for pass in 0..BVH_WARMUP_PASSES + BVH_SAMPLE_PASSES {
        let t0 = Instant::now();
        hits = (0..SCATTER_PICKS).filter(|i| pick(*i).is_some()).count();
        if pass >= BVH_WARMUP_PASSES {
            us_per_ray.push(t0.elapsed().as_secs_f64() * 1_000_000.0 / SCATTER_PICKS as f64);
        }
    }
    (Stats::from_samples(&us_per_ray), black_box(hits))
}
