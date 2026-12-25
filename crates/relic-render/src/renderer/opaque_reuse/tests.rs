use glam::{Quat, Vec2, Vec3};
use relic_core::{
    BoxGeometry, Camera, ColorHookValues, CubeCamera, CylinderGeometry, DirectionalLight, Geometry,
    Lod, Mesh, MorphTarget, NodeId, PerspectiveCamera, PlaneGeometry, Reflector, RefreshPolicy,
    RenderTarget, Scene, SphereGeometry, StandardMaterial, Texture2D, TextureId, Transform,
};

use crate::color_hook::ColorHook;
use crate::mesh::InstanceData;
use crate::renderer::{EVICT_AFTER_FRAMES, RenderStats, Renderer};
use crate::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, TaaConfig, TargetFormats,
};

const W: u32 = 128;
const H: u32 = 96;
const INSTANCE_BYTES: u64 = std::mem::size_of::<InstanceData>() as u64;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn camera(eye: Vec3, target: Vec3) -> Camera {
    PerspectiveCamera::new(0.85, W as f32 / H as f32, 0.1, 120.0)
        .look_at(eye, target)
        .into_camera()
}

fn front() -> Camera {
    camera(Vec3::new(0.0, 4.5, 11.0), Vec3::new(0.0, 0.6, 0.0))
}

/// A shadowed scene with every kind of mesh that shares the opaque batches.
struct Stage {
    scene: Scene,
    parent: NodeId,
    props: Vec<NodeId>,
    texture: TextureId,
}

fn stage() -> Stage {
    let mut scene = Scene::new()
        .with_background(0x0b0f18)
        .with_directional_light(sun(Vec3::new(-0.45, 0.85, 0.35)));
    let texture = scene.add_texture(Texture2D::checkerboard(16, 4, 0xeeaa55, 0x223344));
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(60.0, 60.0),
            StandardMaterial::dielectric_hex(0x7c828d, 0.75),
        )
        .with_cast_shadow(false),
    );
    let parent = scene.add_group("cluster", Transform::IDENTITY);
    let mut props = Vec::new();
    for i in 0..24_i32 {
        let geometry = match i % 4 {
            0 => BoxGeometry::new(0.8, 1.3, 0.8),
            1 => SphereGeometry::new(0.55, 16),
            2 => CylinderGeometry::uniform(0.45, 1.2, 16),
            _ => Geometry::custom(relic_core::box_mesh(Vec3::new(0.7, 0.9, 1.1))),
        };
        let material = match i {
            23 => StandardMaterial::from_hex(0x55aaff).transparent(0.55),
            22 => StandardMaterial::glass(0xddeeff, 0.4).with_transmission(0.8, 1.4),
            _ if i % 5 == 0 => StandardMaterial::from_hex(0xffffff).with_albedo_map(texture),
            _ => StandardMaterial::dielectric_hex(0xd46a4c, 0.45),
        };
        let x = ((i % 6) as f32 - 2.5) * 2.2;
        let z = ((i / 6) as f32 - 1.5) * 3.0;
        props.push(scene.add_mesh_to(
            parent,
            Mesh::new(geometry, material).with_transform(
                Transform::from_xyz(x, 0.7, z).with_rotation(Quat::from_rotation_y(i as f32 * 0.3)),
            ),
        ));
    }
    Stage {
        scene,
        parent,
        props,
        texture,
    }
}

fn sun(direction: Vec3) -> DirectionalLight {
    DirectionalLight::new(direction, 1.6).with_cast_shadow(true)
}

/// Meshes that are prepared outside the mesh cache but drawn from its batches.
fn add_uncached(scene: &mut Scene) -> [NodeId; 2] {
    let cube = relic_core::box_mesh(Vec3::ONE);
    let up = MorphTarget::new("up", vec![[0.0, 0.6, 0.0]; cube.vertices.len()]);
    let morphed = scene.add_mesh(
        Mesh::new(Geometry::custom(cube), StandardMaterial::gold())
            .with_morph_targets(vec![up], vec![1.0])
            .with_xyz(-3.0, 0.6, 4.5),
    );
    let lod = scene.add_lod(
        Lod::new(StandardMaterial::ceramic())
            .add_level(0.0, SphereGeometry::new(0.5, 24))
            .add_level(9.0, SphereGeometry::new(0.5, 8))
            .with_xyz(3.0, 0.6, 4.5),
    );
    [morphed, lod]
}

/// Draws the same frames with the renderer under test and with one that prepares each in full.
struct Twins<'a> {
    gpu: &'a GpuContext,
    formats: TargetFormats,
    reusing: Renderer,
    full: Renderer,
    target: OffscreenTarget,
}

impl<'a> Twins<'a> {
    fn new(gpu: &'a GpuContext) -> Self {
        Self::with_formats(gpu, TargetFormats::single_sample())
    }

    fn with_formats(gpu: &'a GpuContext, formats: TargetFormats) -> Self {
        let mut full = Renderer::new(&gpu.device, formats);
        full.opaque_reuse.disabled = true;
        Self {
            gpu,
            formats,
            reusing: Renderer::new(&gpu.device, formats),
            full,
            target: OffscreenTarget::new(&gpu.device, W, H, formats),
        }
    }

    fn pixels(&self) -> Vec<u8> {
        self.target
            .read_rgba(&self.gpu.device, &self.gpu.queue)
            .expect("readback")
    }

    /// Draws one frame, and compares it with the full twin and with a renderer that never saw
    /// anything else.
    fn frame(&mut self, label: &str, scene: &Scene, camera: &Camera) -> (Vec<u8>, RenderStats) {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        self.reusing
            .render(device, queue, scene, camera, &self.target);
        let got = self.pixels();
        self.full.render(device, queue, scene, camera, &self.target);
        assert!(got == self.pixels(), "{label}: differs from the full twin");
        let mut fresh = Renderer::new(device, self.formats);
        fresh.render(device, queue, scene, camera, &self.target);
        assert!(got == self.pixels(), "{label}: differs from a new renderer");

        let stats = self.reusing.stats();
        let full = self.full.stats();
        assert_eq!(full.reused_instances, 0);
        let counts = |s: &RenderStats| {
            [
                s.draw_calls,
                s.instances,
                s.culled_meshes,
                s.pipeline_switches,
                s.bind_group_switches,
                s.vertex_buffer_switches,
            ]
        };
        assert_eq!(counts(&stats), counts(&full), "{label}: counters");
        assert_eq!(stats.triangles, full.triangles, "{label}: triangles");
        (got, stats)
    }

    /// Draws the same frame until its preparation is carried over.
    fn settle(&mut self, label: &str, scene: &Scene, camera: &Camera) -> Vec<u8> {
        for _ in 0..5 {
            let (pixels, stats) = self.frame(label, scene, camera);
            if stats.reused_instances > 0 {
                return pixels;
            }
        }
        panic!("{label}: a still view is never carried over");
    }
}

/// Every edit has to show in the very next frame after a carried one, and has to change the image
/// so that the comparison means something.
#[test]
fn every_edit_ends_the_reuse() {
    type Edit = fn(&mut Stage, [NodeId; 2]);
    let edits: &[(&str, Edit)] = &[
        ("node moved", |s, _| {
            s.scene.transform_mut(s.props[2]).expect("node").position.y = 1.6;
        }),
        ("node turned and scaled", |s, _| {
            let t = s.scene.transform_mut(s.props[3]).expect("node");
            t.rotation = Quat::from_rotation_x(0.65);
            t.scale = Vec3::new(1.3, 0.8, 1.2);
        }),
        ("parent moved", |s, _| {
            s.scene.transform_mut(s.parent).expect("node").position.x = 1.35;
        }),
        ("node hidden", |s, _| {
            assert!(s.scene.set_visible(s.props[8], false));
        }),
        ("parent hidden", |s, _| {
            assert!(s.scene.set_visible(s.parent, false));
        }),
        ("node moved through the graph", |s, _| {
            let t = Transform::from_xyz(0.0, 2.0, 4.0);
            *s.scene.graph_mut().transform_mut(s.props[1]).expect("node") = t;
        }),
        ("node detached from its parent", |s, _| {
            s.scene.transform_mut(s.parent).expect("node").position.x = 1.0;
            assert!(s.scene.graph_mut().set_parent(s.props[1], None));
        }),
        ("material edited in place", |s, _| {
            s.scene.material_mut(s.props[1]).expect("material").color = [0.1, 0.8, 0.2];
        }),
        ("material turned transparent", |s, _| {
            s.scene.material_mut(s.props[1]).expect("material").opacity = 0.3;
        }),
        ("albedo map removed", |s, _| {
            s.scene
                .material_mut(s.props[20])
                .expect("material")
                .albedo_map = None;
        }),
        ("texture replaced", |s, _| {
            let texture = Texture2D::checkerboard(16, 2, 0x44dd88, 0x111122);
            s.scene.replace_texture(s.texture, texture);
        }),
        ("geometry replaced", |s, _| {
            s.scene.mesh_mut(s.props[5]).expect("mesh").geometry = SphereGeometry::new(0.9, 16);
        }),
        ("shadow no longer cast", |s, _| {
            s.scene.mesh_mut(s.props[7]).expect("mesh").cast_shadow = false;
        }),
        ("shadow no longer received", |s, _| {
            let floor = s.scene.meshes()[0].node;
            s.scene.mesh_mut(floor).expect("mesh").receive_shadow = false;
        }),
        ("mesh added", |s, _| {
            let mesh = Mesh::new(BoxGeometry::cube(0.9), StandardMaterial::ceramic());
            s.scene.add_mesh(mesh.with_xyz(0.2, 1.8, 5.0));
        }),
        ("mesh removed", |s, _| {
            assert!(s.scene.remove_node(s.props[9]));
        }),
        ("mesh replaced by another", |s, _| {
            assert!(s.scene.remove_node(s.props[9]));
            let mesh = Mesh::new(BoxGeometry::cube(0.9), StandardMaterial::ceramic());
            s.scene.add_mesh(mesh.with_xyz(0.2, 1.8, 5.0));
        }),
        ("light turned", |s, _| {
            s.scene
                .set_directional_light(sun(Vec3::new(0.6, 0.7, -0.35)));
        }),
        ("shadows off", |s, _| {
            let light = sun(Vec3::new(-0.45, 0.85, 0.35)).with_cast_shadow(false);
            s.scene.set_directional_light(light);
        }),
        ("bevel changed", |s, _| s.scene.box_bevel = 0.35),
        ("wireframe", |s, _| {
            s.scene
                .material_mut(s.props[1])
                .expect("material")
                .wireframe = true;
        }),
        ("morph weight changed", |s, uncached| {
            let mesh = s.scene.mesh_mut(uncached[0]).expect("mesh");
            mesh.morph_weights[0] = 0.2;
            mesh.morph_generation += 1;
        }),
        ("morphed mesh moved", |s, uncached| {
            s.scene.transform_mut(uncached[0]).expect("node").position.y = 1.4;
        }),
        ("lod moved", |s, uncached| {
            s.scene.transform_mut(uncached[1]).expect("node").position.y = 1.4;
        }),
        ("entity replaced whole", |s, _| {
            let mut other = stage();
            add_uncached(&mut other.scene);
            assert!(other.scene.set_visible(other.props[4], false));
            s.scene = other.scene;
        }),
        ("graph replaced by an edited copy", |s, _| {
            let mut graph = s.scene.graph().clone();
            graph.transform_mut(s.props[2]).expect("node").position.y = 2.2;
            *s.scene.graph_mut() = graph;
        }),
    ];
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut twins = Twins::new(&gpu);
    for (label, edit) in edits {
        let mut stage = stage();
        let uncached = add_uncached(&mut stage.scene);
        let before = twins.settle(label, &stage.scene, &camera);
        edit(&mut stage, uncached);
        let (after, _) = twins.frame(label, &stage.scene, &camera);
        assert!(before != after, "{label}: the edit must be visible");
        let settled = twins.settle(label, &stage.scene, &camera);
        assert!(after == settled, "{label}: a still image must not change");
    }
}

#[test]
fn outlines_are_carried_and_follow_the_selection() {
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut twins = Twins::new(&gpu);
    let mut stage = stage();
    let outlined = |twins: &Twins<'_>| {
        assert_eq!(
            twins.reusing.outline_mesh_draws,
            twins.full.outline_mesh_draws
        );
        twins.reusing.outline_mesh_draws.len()
    };
    twins.settle("none", &stage.scene, &camera);
    assert_eq!(outlined(&twins), 0);
    stage.scene.add_outlined_node(stage.props[1]);
    twins.frame("one", &stage.scene, &camera);
    assert_eq!(outlined(&twins), 1);
    twins.settle("one, still", &stage.scene, &camera);
    assert_eq!(outlined(&twins), 1);
    stage.scene.clear_outlined_nodes();
    twins.frame("none again", &stage.scene, &camera);
    assert_eq!(outlined(&twins), 0);

    // The parent stands at the origin, so its children stay in place when they leave or join it.
    stage.scene.add_outlined_node(stage.parent);
    twins.settle("parent", &stage.scene, &camera);
    let all = outlined(&twins);
    assert!(all > 0);
    for (label, parent) in [("left", None), ("joined", Some(stage.parent))] {
        let graph = stage.scene.graph_mut();
        assert!(graph.set_parent(stage.props[1], parent));
        twins.frame(label, &stage.scene, &camera);
        outlined(&twins);
        twins.settle(label, &stage.scene, &camera);
        outlined(&twins);
    }
    assert_eq!(outlined(&twins), all);
}

/// The last opaque mesh can go while the view stays still, alone or with see-through meshes left.
#[test]
fn a_view_without_opaque_meshes_revives_none() {
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut twins = Twins::new(&gpu);
    for see_through in [false, true] {
        for remove in [false, true] {
            let label = format!("see-through: {see_through}, removed: {remove}");
            let mut scene = Scene::new().with_background(0x0b0f18);
            let opaque: Vec<_> = (0..6_i32)
                .map(|i| {
                    let mesh = Mesh::new(BoxGeometry::cube(0.9), StandardMaterial::ceramic());
                    scene.add_mesh(mesh.with_xyz(i as f32 - 2.5, 0.6, 0.0))
                })
                .collect();
            if see_through {
                for (x, material) in [
                    (-1.0, StandardMaterial::from_hex(0x55aaff).transparent(0.55)),
                    (
                        1.0,
                        StandardMaterial::glass(0xddeeff, 0.4).with_transmission(0.8, 1.4),
                    ),
                ] {
                    let mesh = Mesh::new(SphereGeometry::new(0.7, 16), material);
                    scene.add_mesh(mesh.with_xyz(x, 1.2, 2.0));
                }
            }
            let before = twins.settle(&label, &scene, &camera);
            for node in opaque {
                assert!(if remove {
                    scene.remove_node(node)
                } else {
                    scene.set_visible(node, false)
                });
            }
            let (after, _) = twins.frame(&label, &scene, &camera);
            assert!(before != after, "{label}");
            for _ in 0..4 {
                let (still, _) = twins.frame(&label, &scene, &camera);
                assert!(still == after, "{label}");
            }
        }
    }
}

#[test]
fn cameras_scenes_and_clones_alternate_on_one_renderer() {
    let Some(gpu) = gpu() else { return };
    let mut twins = Twins::new(&gpu);
    let near = front();
    let back = camera(Vec3::new(8.5, 5.0, -7.5), Vec3::new(-1.0, 0.5, 1.0));
    let mut zoomed = near;
    if let relic_core::Projection::Perspective { fov_y_rad, .. } = &mut zoomed.projection {
        *fov_y_rad *= 0.7;
    }

    let mut a = stage();
    twins.settle("near", &a.scene, &near);
    for (label, view) in [
        ("turned", &back),
        ("near again", &near),
        ("zoomed", &zoomed),
    ] {
        let (_, stats) = twins.frame(label, &a.scene, view);
        assert_eq!(stats.reused_instances, 0, "{label}: another view");
        twins.settle(label, &a.scene, view);
    }

    // A clone keeps the scene's number. Edited apart, the two must not stand for one another.
    let mut b = a.scene.clone();
    twins.settle("clone", &b, &near);
    b.material_mut(a.props[1]).expect("material").color = [0.9, 0.1, 0.1];
    a.scene.material_mut(a.props[1]).expect("material").color = [0.1, 0.1, 0.9];
    b.transform_mut(a.props[2]).expect("node").position.y = 1.9;
    a.scene.transform_mut(a.props[3]).expect("node").position.y = 1.9;
    let (first, _) = twins.frame("original", &a.scene, &near);
    for _ in 0..3 {
        let (other, _) = twins.frame("clone", &b, &near);
        assert!(other != first);
        let (again, _) = twins.frame("original", &a.scene, &near);
        assert!(again == first);
    }
    twins.settle("original", &a.scene, &near);
    std::mem::swap(&mut a.scene, &mut b);
    let (swapped, _) = twins.frame("swapped", &a.scene, &near);
    assert!(swapped != first, "the other scene is in this place now");
    std::mem::swap(a.scene.graph_mut(), b.graph_mut());
    twins.frame("graphs swapped", &a.scene, &near);
    twins.settle("graphs swapped", &a.scene, &near);

    // An empty scene in between.
    twins.frame("empty", &Scene::new(), &near);
    twins.settle("after an empty scene", &a.scene, &near);
}

/// Mirrors and probes are drawn between two main views from the same batches.
#[test]
fn offscreen_views_leave_the_carried_view_alone() {
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut twins = Twins::new(&gpu);
    let mut stage = stage();
    stage.scene.add_reflector(
        Reflector::new(6.0, 4.0).with_transform(Transform::from_xyz(0.0, 2.0, -7.0)),
    );
    let probe = stage
        .scene
        .add_cube_camera(CubeCamera::new(Vec3::Y * 2.0).with_refresh(RefreshPolicy::EveryFrame));
    stage.scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.8, 24), StandardMaterial::chrome())
            .with_env_probe(probe)
            .with_xyz(0.0, 2.6, 2.0),
    );
    twins.settle("mirror and probe", &stage.scene, &camera);
    stage
        .scene
        .transform_mut(stage.props[14])
        .expect("node")
        .position
        .y = 2.0;
    twins.frame("moved", &stage.scene, &camera);
    twins.settle("moved, still", &stage.scene, &camera);

    // A scene with render targets takes the uncached path; going back must not revive old draws.
    let target = stage
        .scene
        .add_render_target(RenderTarget::new(32, 32, camera));
    stage.scene.set_visible(stage.props[1], false);
    for _ in 0..3 {
        let (_, stats) = twins.frame("render target", &stage.scene, &camera);
        assert_eq!(stats.reused_instances, 0);
    }
    assert!(stage.scene.remove_render_target(target).is_some());
    twins.settle("without the target", &stage.scene, &camera);
}

#[test]
fn renderer_settings_end_the_reuse() {
    const TINT: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * vec3<f32>(1.0, 0.4, 0.4);
}";
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut stage = stage();
    stage
        .scene
        .set_color_hook_values(Some(ColorHookValues::EMPTY));
    let mut twins = Twins::with_formats(&gpu, TargetFormats::default());
    let plain = twins.settle("plain", &stage.scene, &camera);

    // The new renderer that frames are compared with has no hook: compare the twins alone.
    let hook = ColorHook::new(TINT).expect("a valid hook");
    let mut hooked = Vec::new();
    for renderer in [&mut twins.reusing, &mut twins.full] {
        renderer.set_color_hook(Some(hook.clone()));
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &stage.scene,
            &camera,
            &twins.target,
        );
        let pixels = twins.target.read_rgba(&gpu.device, &gpu.queue);
        hooked.push(pixels.expect("readback"));
        renderer.set_color_hook(None);
    }
    assert!(hooked[0] == hooked[1]);
    assert!(hooked[0] != plain, "the hook must be visible");
    twins.settle("hook removed", &stage.scene, &camera);

    for enabled in [false, true] {
        twins.reusing.set_gpu_culling(enabled);
        twins.full.set_gpu_culling(enabled);
        let (device, queue) = (&gpu.device, &gpu.queue);
        for _ in 0..4 {
            let mut images = Vec::new();
            for renderer in [&mut twins.reusing, &mut twins.full] {
                renderer.render(device, queue, &stage.scene, &camera, &twins.target);
                images.push(twins.target.read_rgba(device, queue).expect("readback"));
            }
            assert!(images[0] == images[1] && images[0] == plain);
        }
        assert!(twins.reusing.stats().reused_instances > 0);
    }
}

/// A batch that is evicted and created again starts with an empty buffer in a reused slot.
#[test]
fn an_evicted_batch_is_uploaded_again() {
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut twins = Twins::new(&gpu);
    let stage = stage();
    twins.settle("first", &stage.scene, &camera);
    let batches = twins.reusing.stats().cached_batches;
    let mut other = Scene::new();
    other.add_mesh(Mesh::new(
        SphereGeometry::new(1.0, 12),
        StandardMaterial::gold(),
    ));
    for renderer in [&mut twins.reusing, &mut twins.full] {
        for _ in 0..=EVICT_AFTER_FRAMES + 1 {
            renderer.render(&gpu.device, &gpu.queue, &other, &camera, &twins.target);
        }
    }
    assert!(twins.reusing.stats().cached_batches < batches, "evicted");
    let (_, stats) = twins.frame("again", &stage.scene, &camera);
    assert_eq!(stats.reused_instances, 0);
    twins.settle("again", &stage.scene, &camera);
}

/// `bytes_uploaded` counts the span of instance data that was written, not what is resident.
#[test]
fn uploads_count_what_was_written() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut scene = Scene::new();
    let nodes: Vec<_> = (0..64_i32)
        .map(|i| {
            let mesh = Mesh::new(SphereGeometry::new(0.2, 8), StandardMaterial::gold());
            scene.add_mesh(mesh.with_xyz((i % 8 - 4) as f32, (i / 8 - 4) as f32, 0.0))
        })
        .collect();
    let camera = camera(Vec3::new(0.0, 0.0, 14.0), Vec3::ZERO);
    let mut bytes = |scene: &Scene| {
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
        renderer.stats().bytes_uploaded
    };
    let first = bytes(&scene);
    let still = bytes(&scene);
    assert!(first >= still + 64 * INSTANCE_BYTES, "all of them once");
    for _ in 0..3 {
        assert_eq!(bytes(&scene), still, "a still frame writes no instances");
    }
    let mut lift = |nodes: &[NodeId], y: f32| {
        for &node in nodes {
            scene.transform_mut(node).expect("node").position.y += y;
        }
        bytes(&scene) - still
    };
    let one = lift(&nodes[10..11], 0.1);
    assert!((1..=INSTANCE_BYTES).contains(&one), "one node: {one}");
    let ends = lift(&[nodes[0], nodes[63]], 0.1);
    assert!(
        (62 * INSTANCE_BYTES..=64 * INSTANCE_BYTES).contains(&ends),
        "the span between two nodes far apart: {ends}"
    );
    assert_eq!(lift(&[], 0.0), 0, "still again");
}

/// Writing the values a scene already has, as a declarative host does each frame, changes nothing.
#[test]
fn writing_equal_values_every_frame_stays_at_rest() {
    let Some(gpu) = gpu() else { return };
    let camera = front();
    let mut twins = Twins::new(&gpu);
    let mut stage = stage();
    twins.settle("first", &stage.scene, &camera);
    for i in 0..6 {
        for &node in &stage.props {
            let material = *stage.scene.material_mut(node).expect("material");
            *stage.scene.material_mut(node).expect("material") = material;
            let transform = stage.scene.graph().node(node).expect("node").transform;
            *stage.scene.transform_mut(node).expect("node") = transform;
        }
        let (_, stats) = twins.frame("rewritten", &stage.scene, &camera);
        assert!(stats.reused_instances > 0, "frame {i}");
    }
}

/// Through temporal anti-aliasing, with its jittered camera, motion vectors and rest detection.
#[test]
fn temporal_history_is_the_same_with_and_without_reuse() {
    let Some(gpu) = gpu() else { return };
    let config = PostProcessConfig::default().with_taa(TaaConfig::new());
    let output = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::single_sample());
    let formats = TargetFormats::default();
    let samples = formats.samples;
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut runs: Vec<_> = [false, true]
        .into_iter()
        .map(|disabled| {
            let mut renderer = Renderer::new(device, formats);
            renderer.opaque_reuse.disabled = disabled;
            let composer = EffectComposer::with_config(device, W, H, samples, config);
            (renderer, composer)
        })
        .collect();
    let mut stage = stage();
    // Uncached meshes, and props that the jitter moves in and out of the edge of the frustum.
    add_uncached(&mut stage.scene);
    for i in 0..60_i32 {
        let angle = i as f32 * 0.21;
        let mesh = Mesh::new(BoxGeometry::cube(0.3), StandardMaterial::ceramic());
        let at = Vec3::new(angle.sin() * 9.0, 0.2, angle.cos() * 9.0);
        stage.scene.add_mesh(mesh.with_position(at));
    }
    let camera = front();
    let mut reused = 0;
    for frame in 0..72 {
        match frame {
            30..36 => {
                let t = stage.scene.transform_mut(stage.props[2]);
                t.expect("node").position.y += 0.1;
            }
            50 => {
                let material = stage.scene.material_mut(stage.props[1]);
                material.expect("material").color = [0.1, 0.8, 0.2];
            }
            // Equal values are not an edit.
            60.. => {
                let same = *stage.scene.material_mut(stage.props[1]).expect("material");
                *stage.scene.material_mut(stage.props[1]).expect("material") = same;
            }
            _ => {}
        }
        let mut images = Vec::new();
        for (renderer, composer) in &mut runs {
            renderer.render_with_composer(composer, device, queue, &stage.scene, &camera, &output);
            images.push(output.read_rgba(device, queue).expect("readback"));
        }
        assert!(images[0] == images[1], "frame {frame} differs");
        let stats = runs[0].0.stats();
        if matches!(frame, 24..30 | 45..50 | 65..) {
            assert!(stats.reused_instances > 0, "frame {frame} is still");
        }
        if matches!(frame, 30..36 | 50) {
            assert_eq!(stats.reused_instances, 0, "frame {frame} is not still");
        }
        reused += u32::from(stats.reused_instances > 0);
    }
    assert!(reused < 72);
    assert_eq!(camera.jitter, Vec2::ZERO);
}

/// Stereo eyes synchronize the same mesh cache, so what they saw must not count as unchanged.
#[cfg(feature = "xr")]
#[test]
fn a_stereo_frame_in_between_ends_the_reuse() {
    use relic_core::{XrPose, XrStereoViews};

    let Some(gpu) = gpu() else { return };
    let camera = front();
    let formats = TargetFormats::single_sample();
    let mut twins = Twins::new(&gpu);
    let mut stage = stage();
    let eyes = [(); 2].map(|()| OffscreenTarget::new(&gpu.device, W, H, formats));
    let views = XrStereoViews::from_head_pose_asymmetric(
        XrPose::from_position(Vec3::new(0.0, 1.35, 9.0)),
        0.072,
        0.95,
        W as f32 / H as f32,
        0.12,
    );
    let before = twins.settle("before", &stage.scene, &camera);
    let node = stage.scene.transform_mut(stage.props[2]);
    node.expect("node").position.y = 1.9;
    for renderer in [&mut twins.reusing, &mut twins.full] {
        renderer.render_stereo(
            &gpu.device,
            &gpu.queue,
            &stage.scene,
            &views,
            (&eyes[0], &eyes[1]),
        );
        assert_eq!(renderer.stats().reused_instances, 0);
    }
    let (after, stats) = twins.frame("after", &stage.scene, &camera);
    assert!(before != after);
    assert_eq!(stats.reused_instances, 0);
    // Stereo turned motion tracking on, and only a composer's frames advance it: the draws are
    // assigned anew from here on, from a carried collection.
    for _ in 0..3 {
        let (still, _) = twins.frame("after, still", &stage.scene, &camera);
        assert!(still == after);
    }
    assert!(twins.reusing.opaque_reuse.carries());
}
