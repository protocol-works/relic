//! `InstancedMesh` through `Renderer`: one node of many instances must shade, shadow and cull
//! exactly like the same props added as separate meshes, and must re-upload only what changed.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Geometry, InstanceBvh, InstancedMesh,
    Mesh, NodeId, PlaneGeometry, Reflector, Scene, StandardMaterial, Transform,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, RenderStats, Renderer,
    TargetFormats,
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

fn prop() -> (Geometry, StandardMaterial) {
    (
        BoxGeometry::new(0.5, 1.4, 0.5),
        StandardMaterial::dielectric_hex(0xd0d4dc, 0.5),
    )
}

fn placement(i: usize) -> Transform {
    let k = i as i32;
    Transform::from_xyz(
        (hash(k, 0) - 0.5) * 40.0,
        0.7 + hash(k, 1) * 0.3,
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

/// The scatter as one instanced node.
fn instanced_scene(turned: bool) -> (Scene, NodeId) {
    let mut scene = base_scene();
    let (geometry, material) = prop();
    let mut mesh = InstancedMesh::from_transforms(geometry, material, (0..COUNT).map(placement));
    for i in 0..COUNT {
        mesh.set_color_at(i, tint(i));
    }
    let node = scene.add_instanced_mesh(mesh);
    *scene.transform_mut(node).expect("node transform") = parent(turned);
    (scene, node)
}

/// Where the scatter's parent sits: moved, and turned as well when `turned`.
fn parent(turned: bool) -> Transform {
    let moved = Transform::from_xyz(1.5, 0.0, -2.0);
    if turned {
        moved.with_rotation(Quat::from_rotation_y(0.4))
    } else {
        moved
    }
}

/// The same scatter as one mesh node per prop.
fn separate_scene(turned: bool, overrides: &[(usize, Mat4, [f32; 3])]) -> Scene {
    let mut scene = base_scene();
    let group = scene.add_group("props", parent(turned));
    let (geometry, material) = prop();
    for i in 0..COUNT {
        let (matrix, tint) = overrides
            .iter()
            .find(|o| o.0 == i)
            .map_or((placement(i).local_matrix(), tint(i)), |o| (o.1, o.2));
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        let mut material = material;
        for (channel, t) in material.color.iter_mut().zip(tint) {
            *channel *= t;
        }
        scene.add_mesh_to(
            group,
            Mesh::new(geometry.clone(), material).with_transform(
                Transform::from_translation(position)
                    .with_rotation(rotation)
                    .with_scale(scale),
            ),
        );
    }
    scene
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

    fn render(
        &mut self,
        gpu: &GpuContext,
        scene: &Scene,
        camera: &Camera,
    ) -> (Vec<u8>, RenderStats) {
        self.renderer
            .render(&gpu.device, &gpu.queue, scene, camera, &self.target);
        let pixels = self
            .target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback of the resolved target");
        (pixels, self.renderer.stats())
    }
}

/// Largest per-channel difference and the number of pixels differing by more than 2.
fn difference(a: &[u8], b: &[u8]) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    let mut max = 0;
    let mut count = 0;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        max = max.max(d);
        count += usize::from(d > 2);
    }
    (max, count)
}

fn assert_same_image(what: &str, a: &[u8], b: &[u8]) {
    let (max, count) = difference(a, b);
    assert!(
        count <= 8,
        "{what}: {count} pixels differ (largest difference {max})"
    );
}

fn assert_changed(what: &str, a: &[u8], b: &[u8]) {
    let (_, count) = difference(a, b);
    assert!(count > 10, "{what}: only {count} pixels differ");
}

/// What a renderer that has never seen `scene` draws.
fn fresh(gpu: &GpuContext, scene: &Scene) -> Vec<u8> {
    Rig::new(gpu).render(gpu, scene, &camera()).0
}

/// `scene` through an [`EffectComposer`] that draws selection outlines and nothing else.
fn composed(gpu: &GpuContext, scene: &Scene) -> Vec<u8> {
    let output = OffscreenTarget::new(
        &gpu.device,
        WIDTH,
        HEIGHT,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut config = PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa();
    config.outline.enabled = true;
    let mut composer = EffectComposer::with_config(&gpu.device, WIDTH, HEIGHT, 1, config);
    Renderer::new(&gpu.device, TargetFormats::default()).render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        scene,
        &camera(),
        &output,
    );
    output
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback of the composed target")
}

#[test]
fn an_instanced_node_draws_the_same_image_as_one_mesh_per_prop() {
    let Some(gpu) = gpu() else { return };
    let (instanced, _) = instanced_scene(false);
    let separate = separate_scene(false, &[]);
    assert_eq!(instanced.graph().len() + COUNT, separate.graph().len());

    let (a, stats_a) = Rig::new(&gpu).render(&gpu, &instanced, &camera());
    let (b, stats_b) = Rig::new(&gpu).render(&gpu, &separate, &camera());
    // Lit, tinted and shadowed alike: the frame has plenty of both lit and shadowed pixels.
    assert_same_image("instanced vs separate", &a, &b);
    let bright = a.as_chunks::<4>().0.iter().filter(|p| p[0] > 120).count();
    assert!(bright > 500, "only {bright} lit pixels");

    assert_eq!(stats_a.uploaded_instances, COUNT as u32);
    assert!(stats_a.shadow_tiles > 0);
    // Chunks outside the view are skipped, and never one that holds a prop the camera sees:
    // every instance is either drawn or culled, and no fewer are drawn than as separate meshes.
    assert!(stats_a.culled_meshes > 0, "nothing was culled");
    assert_eq!(stats_a.instances + stats_a.culled_meshes, COUNT as u32 + 1);
    assert!(stats_a.instances >= stats_b.instances);

    // Under a turned parent the instances land where the separate meshes do. The two fit
    // their directional shadow to slightly different bounds, so compare without shadows.
    let unshadowed = |mut scene: Scene| {
        scene.directional_light.cast_shadow = false;
        Rig::new(&gpu).render(&gpu, &scene, &camera()).0
    };
    assert_same_image(
        "turned parent",
        &unshadowed(instanced_scene(true).0),
        &unshadowed(separate_scene(true, &[])),
    );
}

#[test]
fn only_the_chunks_of_rewritten_instances_are_uploaded_again() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = instanced_scene(false);
    let mut rig = Rig::new(&gpu);
    let (_, first) = rig.render(&gpu, &scene, &camera());
    assert_eq!(first.uploaded_instances, COUNT as u32);

    // An unchanged scene uploads nothing, also when the builder re-states every matrix.
    let mesh = scene.instanced_mesh_mut(node).expect("mesh");
    for i in 0..COUNT {
        mesh.set_transform_at(i, placement(i));
    }
    let (_, idle) = rig.render(&gpu, &scene, &camera());
    assert_eq!(idle.uploaded_instances, 0);

    // Moving one instance and tinting another rewrites their two chunks at most.
    let lifted =
        Mat4::from_translation(Vec3::new(0.0, 3.0, 2.0)) * Mat4::from_scale(Vec3::splat(2.5));
    let red = [1.0, 0.05, 0.05];
    let mesh = scene.instanced_mesh_mut(node).expect("mesh");
    mesh.set_matrix_at(17, lifted);
    mesh.set_color_at(400, red);
    let (partial, stats) = rig.render(&gpu, &scene, &camera());
    assert!(
        (1..=2 * InstanceBvh::CHUNK as u32).contains(&stats.uploaded_instances),
        "uploaded {} instances for two writes",
        stats.uploaded_instances
    );

    // The patched buffer draws what a renderer that never saw the old scene draws.
    let (fresh, _) = Rig::new(&gpu).render(&gpu, &scene, &camera());
    assert_same_image("patched vs fresh", &partial, &fresh);
    let (reference, _) = Rig::new(&gpu).render(
        &gpu,
        &separate_scene(
            false,
            &[
                (17, lifted, tint(17)),
                (400, placement(400).local_matrix(), red),
            ],
        ),
        &camera(),
    );
    assert_same_image("patched vs separate meshes", &partial, &reference);

    // Moving the node re-places every instance.
    scene
        .transform_mut(node)
        .expect("node transform")
        .position
        .x += 1.0;
    let (_, moved) = rig.render(&gpu, &scene, &camera());
    assert_eq!(moved.uploaded_instances, COUNT as u32);
}

#[test]
fn fifty_thousand_instances_cost_one_node_and_a_handful_of_draws() {
    let Some(gpu) = gpu() else { return };
    let mut scene = base_scene();
    let (geometry, material) = prop();
    let count = 50_000;
    let side = 224;
    let node = scene.add_instanced_mesh(InstancedMesh::from_transforms(
        geometry,
        material,
        (0..count).map(|i| {
            Transform::from_xyz(
                ((i % side) as f32 - side as f32 * 0.5) * 1.2,
                0.7,
                ((i / side) as f32 - side as f32 * 0.5) * 1.2,
            )
        }),
    ));
    assert_eq!(scene.graph().len(), 2, "the floor and one instanced node");

    // Everything in view: one draw in the main pass, one per shadow tile, plus the floor.
    let overview = Camera::perspective(
        Vec3::new(0.0, 420.0, 1.0),
        Vec3::ZERO,
        Vec3::Y,
        0.8,
        WIDTH as f32 / HEIGHT as f32,
        1.0,
        2000.0,
    );
    let mut rig = Rig::new(&gpu);
    let (_, all) = rig.render(&gpu, &scene, &overview);
    assert_eq!(all.instances, count as u32 + 1);
    assert_eq!(all.culled_meshes, 0);
    assert!(
        all.draw_calls <= 2 + 2 * all.shadow_tiles,
        "{} draws for {} shadow tiles",
        all.draw_calls,
        all.shadow_tiles
    );

    // From inside the field most chunks are behind or beside the camera.
    let (_, close) = rig.render(&gpu, &scene, &camera());
    assert_eq!(close.uploaded_instances, 0);
    assert!(close.instances < count as u32 / 2);
    assert_eq!(close.instances + close.culled_meshes, count as u32 + 1);

    let hit = scene
        .pick_screen(&camera(), 160.0, 150.0, WIDTH as f32, HEIGHT as f32)
        .expect("the field fills the lower half of the view");
    assert_eq!(hit.tag, node);
    let instance = hit.instance_id.expect("an instance") as usize;
    let centre = scene.instanced_mesh(node).expect("mesh").matrices()[instance]
        .w_axis
        .truncate();
    assert!((centre - hit.point).length() < 1.0);
}

#[test]
fn growing_and_shrinking_the_instance_count_keeps_the_buffer_in_step() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = instanced_scene(false);
    let mut rig = Rig::new(&gpu);
    let (before, _) = rig.render(&gpu, &scene, &camera());

    // Past the capacity of the buffer: it is reallocated, so everything goes up again.
    let grown = COUNT + 300;
    let mesh = scene.instanced_mesh_mut(node).expect("mesh");
    mesh.set_instance_count(grown);
    for i in COUNT..grown {
        mesh.set_transform_at(i, placement(i));
    }
    let (image, stats) = rig.render(&gpu, &scene, &camera());
    assert_eq!(stats.uploaded_instances, grown as u32);
    assert_changed("grown", &image, &before);
    assert_same_image("grown vs fresh", &image, &fresh(&gpu, &scene));

    // Shrunk: the instances that are gone must not linger in the tail of the buffer.
    scene
        .instanced_mesh_mut(node)
        .expect("mesh")
        .set_instance_count(40);
    let (image, stats) = rig.render(&gpu, &scene, &camera());
    assert_eq!(stats.uploaded_instances, 40);
    assert_eq!(stats.instances + stats.culled_meshes, 41);
    assert_same_image("shrunk vs fresh", &image, &fresh(&gpu, &scene));
}

#[test]
fn a_change_baked_into_every_instance_reaches_the_buffer() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = instanced_scene(false);
    let mut rig = Rig::new(&gpu);
    let (mut last, _) = rig.render(&gpu, &scene, &camera());

    type Change = fn(&mut Scene, NodeId);
    let changes: [(&str, Change); 3] = [
        ("geometry", |scene, node| {
            let sphere = Geometry::Sphere {
                radius: 0.6,
                segments: 12,
            };
            scene
                .instanced_mesh_mut(node)
                .expect("mesh")
                .set_geometry(sphere);
        }),
        ("material", |scene, node| {
            scene.material_mut(node).expect("material").color = [0.9, 0.15, 0.1];
        }),
        ("receive_shadow", |scene, node| {
            scene.instanced_mesh_mut(node).expect("mesh").receive_shadow = false;
        }),
    ];
    for (what, change) in changes {
        change(&mut scene, node);
        let (image, stats) = rig.render(&gpu, &scene, &camera());
        assert_eq!(stats.uploaded_instances, COUNT as u32, "{what}");
        assert_changed(what, &image, &last);
        assert_same_image(what, &image, &fresh(&gpu, &scene));
        let (_, idle) = rig.render(&gpu, &scene, &camera());
        assert_eq!(
            idle.uploaded_instances, 0,
            "{what}: a settled mesh uploads nothing"
        );
        last = image;
    }
}

#[test]
fn a_removed_node_is_not_drawn_and_its_successor_starts_from_nothing() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = instanced_scene(false);
    let mut rig = Rig::new(&gpu);
    rig.render(&gpu, &scene, &camera());

    assert!(scene.remove_node(node));
    let (image, stats) = rig.render(&gpu, &scene, &camera());
    assert_eq!(stats.uploaded_instances, 0);
    assert_same_image("removed", &image, &fresh(&gpu, &base_scene()));

    // A new mesh, possibly under the id the old one had, owes nothing to the old buffer.
    let (geometry, material) = prop();
    scene.add_instanced_mesh(InstancedMesh::from_transforms(
        geometry,
        material,
        (0..50).map(|i| placement(i + 1000)),
    ));
    let (image, stats) = rig.render(&gpu, &scene, &camera());
    assert_eq!(stats.uploaded_instances, 50);
    assert_same_image("successor", &image, &fresh(&gpu, &scene));
}

#[test]
fn culling_can_be_switched_off_and_a_clone_uploads_for_itself() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, node) = instanced_scene(false);
    let mut rig = Rig::new(&gpu);
    let (culled, _) = rig.render(&gpu, &scene, &camera());

    scene.instanced_mesh_mut(node).expect("mesh").frustum_culled = false;
    let (image, stats) = rig.render(&gpu, &scene, &camera());
    assert_eq!(stats.instances, COUNT as u32 + 1);
    assert_eq!(stats.culled_meshes, 0);
    assert_same_image("culling off", &image, &culled);

    // A clone shares no buffer with the mesh it came from: it is uploaded once, whole.
    let twin = scene.instanced_mesh(node).expect("mesh").clone();
    let twin = scene.add_instanced_mesh(twin);
    scene
        .transform_mut(twin)
        .expect("node transform")
        .position
        .y = 2.0;
    let (image, stats) = rig.render(&gpu, &scene, &camera());
    assert_eq!(stats.uploaded_instances, COUNT as u32);
    assert_changed("clone", &image, &culled);
    assert_same_image("clone vs fresh", &image, &fresh(&gpu, &scene));
}

#[test]
fn one_instance_matches_a_mesh_when_translucent_refractive_or_outlined() {
    let Some(gpu) = gpu() else { return };
    let (geometry, opaque) = prop();
    let placed = Transform::from_xyz(0.0, 2.0, 0.0).with_uniform_scale(4.0);
    let empty = composed(&gpu, &base_scene());
    for (what, material) in [
        ("opaque", opaque),
        ("translucent", StandardMaterial::glass(0x66aaff, 0.5)),
        (
            "refractive",
            StandardMaterial::refractive_glass(0xffffff, 1.5, 0.05),
        ),
    ] {
        let mut instanced = base_scene();
        let node = instanced.add_instanced_mesh(InstancedMesh::from_transforms(
            geometry.clone(),
            material,
            [placed],
        ));
        let mut separate = base_scene();
        let mesh = separate.add_mesh(Mesh::new(geometry.clone(), material).with_transform(placed));

        let plain = composed(&gpu, &instanced);
        assert_changed(what, &plain, &empty);
        assert_same_image(what, &plain, &composed(&gpu, &separate));

        instanced.add_outlined_node(node);
        separate.add_outlined_node(mesh);
        let outlined = composed(&gpu, &instanced);
        assert_changed(&format!("{what}, outlined"), &outlined, &plain);
        assert_same_image(
            &format!("{what}, outlined"),
            &outlined,
            &composed(&gpu, &separate),
        );
    }
}

#[test]
fn an_upload_made_while_drawing_a_mirror_is_still_counted() {
    let Some(gpu) = gpu() else { return };
    let (mut scene, _) = instanced_scene(false);
    scene.add_reflector(Reflector::new(20.0, 20.0));
    let mut rig = Rig::new(&gpu);

    // The mirror's view is drawn first and is the one that writes the instances.
    let (_, first) = rig.render(&gpu, &scene, &camera());
    assert!(first.offscreen_views > 0, "the mirror was not drawn");
    assert_eq!(first.uploaded_instances, COUNT as u32);
    let (_, idle) = rig.render(&gpu, &scene, &camera());
    assert_eq!(idle.uploaded_instances, 0);
}
