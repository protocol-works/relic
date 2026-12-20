//! Scenes number their nodes from the start, so two of them drawn or warmed by one [`Renderer`]
//! hold different things under the same [`relic_core::NodeId`]. What is drawn then must be what a
//! renderer that never saw the other scene draws.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BatchedMesh, BoxGeometry, Camera, CylinderGeometry, Geometry, InstancedMesh,
    Scene, Skeleton, SkinnedMesh, SphereGeometry, StandardMaterial, Transform,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats, WarmBudget};

const SIZE: (u32, u32) = (120, 80);

struct Rig {
    ctx: GpuContext,
    target: OffscreenTarget,
}

impl Rig {
    fn new() -> Option<Self> {
        let ctx = match GpuContext::headless() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return None;
            }
        };
        let target = OffscreenTarget::new(&ctx.device, SIZE.0, SIZE.1, TargetFormats::default());
        Some(Self { ctx, target })
    }

    /// `gpu_culling` changes nothing without the `compute` feature.
    fn renderer(&self, gpu_culling: bool) -> Renderer {
        let mut renderer = Renderer::new(&self.ctx.device, TargetFormats::default());
        renderer.set_gpu_culling(gpu_culling);
        renderer
    }

    /// Draws `scene` with the camera `x` to the right.
    fn draw(&self, renderer: &mut Renderer, scene: &Scene, x: f32) -> Vec<u8> {
        let (device, queue) = (&self.ctx.device, &self.ctx.queue);
        let eye = Vec3::X * x;
        let aspect = SIZE.0 as f32 / SIZE.1 as f32;
        let camera = Camera::perspective(eye, eye + Vec3::NEG_Z, Vec3::Y, 0.9, aspect, 0.1, 50.0);
        renderer.render(device, queue, scene, &camera, &self.target);
        self.target
            .read_rgba(device, queue)
            .expect("readback target")
    }

    fn warm(&self, renderer: &mut Renderer, scene: &Scene) {
        let budget = WarmBudget::unlimited();
        let progress = renderer.warm_scene(&self.ctx.device, &self.ctx.queue, scene, budget);
        assert!(progress.complete);
    }
}

/// A row of five instances of `geometry`, the first node of its scene.
fn row_of(geometry: impl Into<Geometry>) -> Scene {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    scene.add_instanced_mesh(InstancedMesh::from_transforms(
        geometry,
        StandardMaterial::dielectric_hex(0x4ea8de, 0.4),
        (-2..=2).map(|i| Transform::from_xyz(i as f32 * 1.1, 0.0, -6.0)),
    ));
    scene
}

/// `count` rows of instances, as many batched meshes of two parts and as many skinned meshes, all
/// of `geometry`.
fn crowd_of(geometry: impl Into<Geometry>, count: usize) -> Scene {
    let geometry = geometry.into();
    let paint = StandardMaterial::dielectric_hex(0x4ea8de, 0.4);
    let mesh = geometry.to_mesh_data();
    let vertices = mesh.vertices.len();
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    for i in 0..count {
        let at = |x: f32| Transform::from_xyz(x, i as f32 * 0.4 - 1.8, -6.0);
        scene.add_instanced_mesh(InstancedMesh::from_transforms(
            geometry.clone(),
            paint,
            [at(-2.2), at(-1.1)],
        ));
        let mut batch = BatchedMesh::new(paint);
        for x in [0.0, 1.1] {
            let part = batch.add_geometry(geometry.clone());
            batch.add_instance(part, at(x).local_matrix());
        }
        scene.add_batched_mesh(batch);
        let skeleton = Skeleton::new(Vec::new(), Vec::new());
        let (joints, weights) = (vec![[0; 4]; vertices], vec![[1.0, 0.0, 0.0, 0.0]; vertices]);
        scene.add_skinned_mesh(
            SkinnedMesh::new(mesh.clone(), joints, weights, skeleton, paint)
                .with_transform(at(2.2)),
        );
    }
    scene
}

fn assert_same_picture(label: &str, got: &[u8], want: &[u8]) {
    let wrong = got
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0)
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
        .count();
    assert_eq!(wrong, 0, "{label}: {wrong} pixels are wrong");
}

/// A scene warmed while a batch is off screen for a frame takes its instance buffer away. The
/// batch drawn next has a new, empty one, and its instances have to be written to it again.
#[test]
fn a_batch_replaced_by_warming_is_written_again() {
    let Some(rig) = Rig::new() else { return };
    let on_screen = row_of(BoxGeometry::cube(0.8));
    let ahead = row_of(SphereGeometry::new(0.4, 12));
    for gpu_culling in [false, true] {
        let mut renderer = rig.renderer(gpu_culling);
        let before = rig.draw(&mut renderer, &on_screen, 0.0);
        rig.draw(&mut renderer, &Scene::new(), 0.0);
        rig.warm(&mut renderer, &ahead);
        let after = rig.draw(&mut renderer, &on_screen, 0.0);
        assert_same_picture(&format!("GPU culling {gpu_culling}"), &after, &before);
    }
}

/// The opaque render bundle recorded with the batch lost to a warmed scene must not be replayed
/// for the batch that takes its place: it holds the old one's buffers, camera included.
#[test]
fn a_batch_replaced_by_warming_is_not_drawn_from_the_old_render_bundle() {
    let Some(rig) = Rig::new() else { return };
    let on_screen = row_of(BoxGeometry::cube(0.8));
    let ahead = row_of(SphereGeometry::new(0.4, 12));
    for gpu_culling in [false, true] {
        let mut plain = rig.renderer(gpu_culling);
        let mut warmed = rig.renderer(gpu_culling);
        for frame in 0..7 {
            if frame == 3 {
                let replays = warmed.stats().render_bundle_replays;
                assert_eq!(replays, 1, "a recorded bundle is what this is about");
                rig.draw(&mut warmed, &Scene::new(), 0.0);
                rig.warm(&mut warmed, &ahead);
            }
            let x = 0.04 * frame as f32;
            let want = rig.draw(&mut plain, &on_screen, x);
            let got = rig.draw(&mut warmed, &on_screen, x);
            let label = format!("frame {frame}, GPU culling {gpu_culling}");
            assert_same_picture(&label, &got, &want);
        }
    }
}

/// The same for a plain cut: two meshes with as many indices under one node make draw lists that
/// differ in nothing but their buffers.
#[test]
fn a_scene_after_a_cut_is_not_drawn_from_the_bundle_of_the_one_before() {
    let Some(rig) = Rig::new() else { return };
    let first = row_of(CylinderGeometry::new(0.2, 0.2, 1.4, 16));
    let second = row_of(CylinderGeometry::new(0.5, 0.5, 0.4, 16));
    for gpu_culling in [false, true] {
        let mut renderer = rig.renderer(gpu_culling);
        // With GPU culling the draw list takes a few frames to settle before it is recorded.
        for _ in 0..5 {
            rig.draw(&mut renderer, &first, 0.0);
        }
        let replays = renderer.stats().render_bundle_replays;
        assert_eq!(replays, 1, "a recorded bundle is what this is about");
        let mut fresh = rig.renderer(gpu_culling);
        for frame in 0..4 {
            let want = rig.draw(&mut fresh, &second, 0.0);
            let got = rig.draw(&mut renderer, &second, 0.0);
            let label = format!("frame {frame} after the cut, GPU culling {gpu_culling}");
            assert_same_picture(&label, &got, &want);
        }
    }
}

/// Two scenes with a box batch under one node share its instance buffer. The scene drawn without
/// GPU culling writes its own instances into it, so the other's have to be composed again.
#[test]
fn a_batch_is_written_again_after_a_scene_drawn_without_gpu_culling() {
    let Some(rig) = Rig::new() else { return };
    let first = row_of(BoxGeometry::cube(0.8));
    let second = row_of(BoxGeometry::cube(0.4));
    let mut plain = rig.renderer(true);
    let mut renderer = rig.renderer(true);
    for frame in 0..8 {
        let x = 0.04 * frame as f32;
        if frame == 3 {
            renderer.set_gpu_culling(false);
            rig.draw(&mut renderer, &second, x);
            renderer.set_gpu_culling(true);
        }
        let want = rig.draw(&mut plain, &first, x);
        let got = rig.draw(&mut renderer, &first, x);
        assert_same_picture(&format!("frame {frame}"), &got, &want);
    }
}

/// Warming is called once per frame, with a budget, until it reports that it is complete. A scene
/// on screen with more meshes under the same nodes than the budget allows must not keep it from
/// getting there, nor have its own meshes uploaded again every frame meanwhile.
#[test]
fn warming_ends_while_another_scene_is_on_screen() {
    let Some(rig) = Rig::new() else { return };
    let budget = WarmBudget::default();
    let on_screen = crowd_of(BoxGeometry::cube(0.3), 10);
    let ahead = crowd_of(SphereGeometry::new(0.2, 12), 10);
    for gpu_culling in [false, true] {
        let label = format!("GPU culling {gpu_culling}");
        let mut renderer = rig.renderer(gpu_culling);
        let mut before = Vec::new();
        for _ in 0..3 {
            before = rig.draw(&mut renderer, &on_screen, 0.0);
        }
        let complete = (0..8).any(|_| {
            let progress = renderer.warm_scene(&rig.ctx.device, &rig.ctx.queue, &ahead, budget);
            let picture = rig.draw(&mut renderer, &on_screen, 0.0);
            assert_same_picture(&label, &picture, &before);
            assert_eq!(renderer.stats().uploaded_instances, 0, "{label}: at rest");
            progress.complete
        });
        assert!(complete, "{label}: still not warm after 8 frames");

        let mut fresh = rig.renderer(gpu_culling);
        for frame in 0..2 {
            let want = rig.draw(&mut fresh, &ahead, 0.0);
            let got = rig.draw(&mut renderer, &ahead, 0.0);
            assert_same_picture(&format!("{label}, frame {frame} of the cut"), &got, &want);
        }
    }
}
