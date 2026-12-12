//! `BatchedMesh` through `Renderer`: one node of several geometries must shade, shadow, cull and
//! outline exactly like the same props added as separate meshes, and must re-upload only what
//! changed.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BatchedMesh, BoxGeometry, Camera, CylinderGeometry, DirectionalLight, Geometry,
    InstanceBvh, Mesh, NodeId, PlaneGeometry, Scene, SphereGeometry, StandardMaterial, Transform,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, OutlineConfig, PostProcessConfig, RenderStats,
    Renderer, TargetFormats,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 200;
const COUNT: usize = 600;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn base_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x05070c)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.2))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.8, 0.3), 1.2).with_cast_shadow(true),
        );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(60.0, 60.0),
            StandardMaterial::dielectric_hex(0x8a8f99, 0.7),
        )
        .with_cast_shadow(false),
    );
    scene
}

fn geometries() -> [Geometry; 3] {
    [
        BoxGeometry::new(0.5, 1.4, 0.5),
        SphereGeometry::new(0.5, 24),
        CylinderGeometry::new(0.2, 0.45, 1.6, 20),
    ]
}

fn material() -> StandardMaterial {
    StandardMaterial::dielectric_hex(0xd0d4dc, 0.5)
}

fn geometry_of(i: usize) -> u32 {
    (hash(i as i32, 8) * 3.0) as u32 % 3
}

fn placement(i: usize) -> Transform {
    let k = i as i32;
    Transform::from_xyz(
        (hash(k, 0) - 0.5) * 40.0,
        0.8 + hash(k, 1) * 0.3,
        (hash(k, 2) - 0.5) * 40.0,
    )
    .with_rotation(Quat::from_rotation_y(hash(k, 3) * 6.0))
    .with_uniform_scale(0.6 + hash(k, 4) * 0.8)
}

fn tint(i: usize) -> [f32; 3] {
    let k = i as i32;
    [
        0.3 + 0.7 * hash(k, 5),
        0.3 + 0.7 * hash(k, 6),
        0.3 + 0.7 * hash(k, 7),
    ]
}

fn parent() -> Transform {
    Transform::from_xyz(1.5, 0.0, -2.0).with_rotation(Quat::from_rotation_y(0.4))
}

/// The props as one batched node.
fn batched_scene() -> (Scene, NodeId) {
    let mut scene = base_scene();
    let mut batch = BatchedMesh::from_geometries(geometries(), material());
    for i in 0..COUNT {
        batch.add_instance(geometry_of(i), placement(i).local_matrix());
        batch.set_color_at(i, tint(i));
    }
    let node = scene.add_batched_mesh(batch);
    *scene.transform_mut(node).expect("node transform") = parent();
    (scene, node)
}

/// What the separate scene states differently from the batch: `(instance, geometry, matrix)`.
type Override = (usize, u32, Mat4);

/// The same props as one mesh node per prop, under one group.
fn separate_scene(overrides: &[Override]) -> (Scene, NodeId) {
    separate_scene_of(material(), overrides)
}

/// [`separate_scene`] with every prop surfaced by `surface`.
fn separate_scene_of(surface: StandardMaterial, overrides: &[Override]) -> (Scene, NodeId) {
    let mut scene = base_scene();
    let group = scene.add_group("props", parent());
    let geometries = geometries();
    for i in 0..COUNT {
        let (geometry, matrix) = overrides
            .iter()
            .find(|o| o.0 == i)
            .map_or((geometry_of(i), placement(i).local_matrix()), |o| {
                (o.1, o.2)
            });
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        let mut material = surface;
        for (channel, t) in material.color.iter_mut().zip(tint(i)) {
            *channel *= t;
        }
        scene.add_mesh_to(
            group,
            Mesh::new(geometries[geometry as usize].clone(), material).with_transform(
                Transform::from_translation(position)
                    .with_rotation(rotation)
                    .with_scale(scale),
            ),
        );
    }
    (scene, group)
}

fn camera() -> Camera {
    Camera::perspective(
        Vec3::new(10.0, 9.0, 16.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::Y,
        0.8,
        WIDTH as f32 / HEIGHT as f32,
        0.1,
        200.0,
    )
}

struct Rig {
    renderer: Renderer,
    target: OffscreenTarget,
}

impl Rig {
    fn new(gpu: &GpuContext) -> Self {
        let formats = TargetFormats::default();
        Self {
            renderer: Renderer::new(&gpu.device, formats),
            target: OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats),
        }
    }

    fn render(&mut self, gpu: &GpuContext, scene: &Scene) -> (Vec<u8>, RenderStats) {
        self.renderer
            .render(&gpu.device, &gpu.queue, scene, &camera(), &self.target);
        let pixels = self
            .target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback of the resolved target");
        (pixels, self.renderer.stats())
    }
}

/// Number of pixels with a channel differing by more than 2.
fn differing(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(pa, pb)| (0..3).any(|c| pa[c].abs_diff(pb[c]) > 2))
        .count()
}

fn assert_same_image(what: &str, a: &[u8], b: &[u8]) {
    let count = differing(a, b);
    assert!(count <= 8, "{what}: {count} pixels differ");
}

/// The scene without its directional shadow. A batch and separate meshes fit that shadow to
/// slightly different bounds under a turned parent, so images are compared without it.
fn unshadowed(mut scene: Scene) -> Scene {
    scene.directional_light.cast_shadow = false;
    scene
}

#[test]
fn a_batched_node_draws_the_same_image_as_one_mesh_per_prop() {
    let Some(gpu) = gpu() else { return };
    let (batched, _) = batched_scene();
    let (separate, _) = separate_scene(&[]);
    assert_eq!(batched.graph().len() + COUNT, separate.graph().len());

    let (image, stats) = Rig::new(&gpu).render(&gpu, &batched);
    assert_eq!(stats.uploaded_instances, COUNT as u32);
    // Shadows are cast, chunks outside the view are skipped, and each geometry is drawn.
    assert!(stats.shadow_tiles > 0);
    assert!(stats.culled_meshes > 0, "nothing was culled");
    assert!(stats.instances < COUNT as u32 + 1);
    let bright = image
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 120)
        .count();
    assert!(bright > 500, "only {bright} lit pixels");
    let (unlit, _) = Rig::new(&gpu).render(&gpu, &unshadowed(batched_scene().0));
    assert!(differing(&image, &unlit) > 200, "the batch casts no shadow");

    let (reference, _) = Rig::new(&gpu).render(&gpu, &unshadowed(separate));
    assert_same_image("batched vs separate", &unlit, &reference);
}

#[test]
fn only_what_changed_in_a_batch_is_uploaded_again() {
    let Some(gpu) = gpu() else { return };
    let (scene, node) = batched_scene();
    let mut scene = unshadowed(scene);
    let mut rig = Rig::new(&gpu);
    let (_, first) = rig.render(&gpu, &scene);
    assert_eq!(first.uploaded_instances, COUNT as u32);

    // An unchanged batch uploads nothing, also when the builder re-states every instance.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    for i in 0..COUNT {
        batch.set_instance_at(i, geometry_of(i), placement(i).local_matrix());
    }
    let (_, idle) = rig.render(&gpu, &scene);
    assert_eq!(idle.uploaded_instances, 0);

    // Moving one instance rewrites its chunk, not the batch.
    let lifted =
        Mat4::from_translation(Vec3::new(0.0, 3.0, 2.0)) * Mat4::from_scale(Vec3::splat(2.5));
    let batch = scene.batched_mesh_mut(node).expect("batch");
    batch.set_matrix_at(17, lifted);
    let (_, moved) = rig.render(&gpu, &scene);
    assert!(
        (1..=InstanceBvh::CHUNK as u32).contains(&moved.uploaded_instances),
        "uploaded {} instances for one write",
        moved.uploaded_instances
    );

    // An instance that changes geometry re-uploads the two geometries involved, not the third.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    let (from, to) = (geometry_of(400), (geometry_of(400) + 1) % 3);
    batch.set_geometry_id_at(400, to);
    let involved = batch.instance_ids(from).len() + batch.instance_ids(to).len();
    assert!(involved < COUNT);
    let (patched, swapped) = rig.render(&gpu, &scene);
    assert_eq!(swapped.uploaded_instances, involved as u32);

    // The patched buffers draw what a renderer that never saw the old batch draws.
    let (fresh, _) = Rig::new(&gpu).render(&gpu, &scene);
    assert_same_image("patched vs fresh", &patched, &fresh);
    let overrides = [
        (17, geometry_of(17), lifted),
        (400, to, placement(400).local_matrix()),
    ];
    let (reference, _) = Rig::new(&gpu).render(&gpu, &unshadowed(separate_scene(&overrides).0));
    assert_same_image("patched vs separate meshes", &patched, &reference);
}

#[test]
fn an_outlined_batch_is_outlined_like_the_separate_meshes() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let config = PostProcessConfig::new()
        .without_bloom()
        .without_ssao()
        .without_fxaa()
        .with_outline(OutlineConfig::gold(3.0));
    let render = |scene: &Scene| {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut composer = EffectComposer::with_config(&gpu.device, WIDTH, HEIGHT, 4, config);
        let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            scene,
            &camera(),
            &target,
        );
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback of the composed target")
    };

    let (batched, node) = batched_scene();
    let mut batched = unshadowed(batched);
    let plain = render(&batched);
    batched.set_outlined_nodes([node]);
    let outlined = render(&batched);
    assert!(
        differing(&plain, &outlined) > 300,
        "the outline changed {} pixels",
        differing(&plain, &outlined)
    );

    let (separate, group) = separate_scene(&[]);
    let mut separate = unshadowed(separate);
    separate.set_outlined_nodes([group]);
    assert_same_image("outlined batch vs meshes", &outlined, &render(&separate));
}

/// Renders `scene` with the long-lived `rig` and with a renderer that has seen nothing before,
/// and requires the same image: no buffer or upload state of an earlier frame may show.
fn assert_follows(what: &str, gpu: &GpuContext, rig: &mut Rig, scene: &Scene) -> Vec<u8> {
    let (kept, _) = rig.render(gpu, scene);
    let (fresh, _) = Rig::new(gpu).render(gpu, scene);
    assert_same_image(what, &kept, &fresh);
    kept
}

#[test]
fn a_long_lived_renderer_follows_a_batch_through_structural_changes() {
    let Some(gpu) = gpu() else { return };
    let (scene, node) = batched_scene();
    let mut scene = unshadowed(scene);
    let mut rig = Rig::new(&gpu);
    let full = assert_follows("first frame", &gpu, &mut rig, &scene);

    // A shorter geometry list: the instances of the dropped geometry draw the first one.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    batch.set_geometries(geometries().into_iter().take(2));
    assert_eq!(batch.instance_ids(2).len(), 0);
    let shorter = assert_follows("shorter geometry list", &gpu, &mut rig, &scene);
    assert!(
        differing(&full, &shorter) > 50,
        "dropping a geometry showed"
    );

    // A geometry emptied, drawn empty, then filled again.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    let emptied: Vec<u32> = batch.instance_ids(1).to_vec();
    for &id in &emptied {
        batch.set_geometry_id_at(id as usize, 0);
    }
    assert_follows("emptied geometry", &gpu, &mut rig, &scene);
    let batch = scene.batched_mesh_mut(node).expect("batch");
    for &id in &emptied {
        batch.set_geometry_id_at(id as usize, 1);
    }
    let refilled = assert_follows("refilled geometry", &gpu, &mut rig, &scene);
    assert_same_image("refilled vs before", &refilled, &shorter);

    // Another geometry under an id that is in use: its instances draw the new one.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    batch.set_geometries([geometries()[0].clone(), BoxGeometry::new(0.9, 0.3, 0.9)]);
    let replaced = assert_follows("replaced geometry", &gpu, &mut rig, &scene);
    assert!(
        differing(&refilled, &replaced) > 50,
        "the new geometry showed"
    );

    // Fewer instances, then more than before.
    let batch = scene.batched_mesh_mut(node).expect("batch");
    batch.set_instance_count(COUNT / 3);
    assert_follows("fewer instances", &gpu, &mut rig, &scene);
    let batch = scene.batched_mesh_mut(node).expect("batch");
    batch.set_instance_count(COUNT + 100);
    for i in COUNT / 3..COUNT + 100 {
        batch.set_instance_at(i, (i % 2) as u32, placement(i).local_matrix());
    }
    assert_follows("more instances", &gpu, &mut rig, &scene);

    // The node removed, drawn without, and a different batch added in its place.
    assert!(scene.remove_node(node));
    let (gone, _) = rig.render(&gpu, &scene);
    let (empty, _) = Rig::new(&gpu).render(&gpu, &unshadowed(base_scene()));
    assert_same_image("removed batch", &gone, &empty);
    let mut again = BatchedMesh::from_geometries(geometries(), material());
    for i in 0..COUNT / 2 {
        again.add_instance(geometry_of(i + 7), placement(i).local_matrix());
    }
    scene.add_batched_mesh(again);
    assert_follows("batch added after a removal", &gpu, &mut rig, &scene);
}

#[test]
fn a_keyed_node_switches_between_an_instanced_mesh_and_a_batch() {
    let Some(gpu) = gpu() else { return };
    let mut scene = unshadowed(base_scene());
    let mut rig = Rig::new(&gpu);
    let place_instanced = |scene: &mut Scene| {
        let mut node =
            scene.upsert_instanced_mesh("props", geometries()[0].clone(), material(), 90);
        let mesh = node.instances().expect("instanced mesh");
        for i in 0..90 {
            mesh.set_matrix_at(i, placement(i).local_matrix());
        }
    };
    let place_batched = |scene: &mut Scene| {
        let mut node = scene.upsert_batched_mesh("props", geometries(), material(), 90);
        let batch = node.batch().expect("batch");
        for i in 0..90 {
            batch.set_instance_at(i, geometry_of(i), placement(i).local_matrix());
        }
    };

    place_instanced(&mut scene);
    let instanced = assert_follows("instanced", &gpu, &mut rig, &scene);
    place_batched(&mut scene);
    assert_eq!(scene.instanced_meshes().len(), 0);
    let batched = assert_follows("batched in its place", &gpu, &mut rig, &scene);
    assert!(differing(&instanced, &batched) > 50, "the shapes changed");
    place_instanced(&mut scene);
    assert_eq!(scene.batched_meshes().len(), 0);
    let back = assert_follows("instanced again", &gpu, &mut rig, &scene);
    assert_same_image("instanced before and after", &back, &instanced);
}

#[test]
fn a_translucent_and_a_refractive_batch_are_drawn_and_kept_up_to_date() {
    let Some(gpu) = gpu() else { return };
    let (opaque, _) = Rig::new(&gpu).render(&gpu, &unshadowed(batched_scene().0));
    let (empty, _) = Rig::new(&gpu).render(&gpu, &unshadowed(base_scene()));

    let mut translucent = material();
    translucent.opacity = 0.45;
    let mut refractive = material();
    refractive.transmission = 0.9;
    assert!(translucent.is_transparent() && refractive.is_transmissive());

    for (what, surface) in [("translucent", translucent), ("refractive", refractive)] {
        let (scene, node) = batched_scene();
        let mut scene = unshadowed(scene);
        scene.batched_mesh_mut(node).expect("batch").material = surface;
        let mut rig = Rig::new(&gpu);
        let image = assert_follows(what, &gpu, &mut rig, &scene);
        // The batch is drawn, and not as an opaque one.
        assert!(differing(&image, &empty) > 500, "{what}: nothing was drawn");
        assert!(differing(&image, &opaque) > 500, "{what}: drawn as opaque");
        // Refraction does not depend on the order props are drawn in, so a refractive batch
        // matches one refractive mesh per prop. Translucent props blend in draw order, which a
        // batch sorts per geometry and separate meshes per prop.
        if surface.is_transmissive() {
            let separate = unshadowed(separate_scene_of(surface, &[]).0);
            let (reference, _) = Rig::new(&gpu).render(&gpu, &separate);
            assert_same_image("refractive batch vs meshes", &image, &reference);
        }

        // A moved instance and one that changed geometry reach the image.
        let batch = scene.batched_mesh_mut(node).expect("batch");
        batch.set_matrix_at(
            17,
            Mat4::from_translation(Vec3::new(0.0, 3.0, 2.0)) * Mat4::from_scale(Vec3::splat(2.5)),
        );
        batch.set_geometry_id_at(400, (geometry_of(400) + 1) % 3);
        let edited = assert_follows(what, &gpu, &mut rig, &scene);
        assert!(
            differing(&image, &edited) > 20,
            "{what}: the edit did not show"
        );
    }
}
