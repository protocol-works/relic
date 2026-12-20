//! Scenes number their nodes from the start, so morphed meshes of two scenes drawn by one
//! [`Renderer`] share a [`relic_core::NodeId`]. Each has to be drawn with its own geometry and
//! weights, as by a renderer that never saw the other scene.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, Geometry, Mesh, MeshData, MorphTarget, PlaneGeometry, Scene,
    ShaderMaterial, Skeleton, SkinnedMesh, SphereGeometry, SpotLight, StandardMaterial, Vertex,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const SIZE: (u32, u32) = (160, 120);

fn gpu() -> Option<GpuContext> {
    GpuContext::headless()
        .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
        .ok()
}

/// A floor under a spot light that casts shadows.
fn stage() -> Scene {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(16.0, 16.0),
        StandardMaterial::dielectric_hex(0xdddddd, 0.8),
    ));
    let above = Vec3::new(0.0, 8.0, 0.0);
    scene.add_spot_light(
        SpotLight::new(above, Vec3::NEG_Y, 0xffffff, 40.0, 30.0, 0.7).with_cast_shadow(true),
    );
    scene
}

fn paint() -> StandardMaterial {
    StandardMaterial::dielectric_hex(0x4ea8de, 0.4)
}

/// `geometry` as a mesh hovering over the floor.
fn hovering(geometry: impl Into<Geometry>) -> MeshData {
    let mut mesh = geometry.into().to_mesh_data();
    for vertex in &mut mesh.vertices {
        vertex.pos[1] += 1.5;
    }
    mesh
}

/// A morph that moves every vertex of `mesh` by `x`.
fn slide(mesh: &MeshData, x: f32) -> Vec<MorphTarget> {
    vec![MorphTarget::new(
        "slide",
        vec![[x, 0.0, 0.0]; mesh.vertices.len()],
    )]
}

/// Draws `first` for a few frames and then `second`, and compares each frame of `second` with
/// that of a renderer that draws nothing else.
fn assert_second_is_drawn_as_itself(label: &str, first: &Scene, second: &Scene) {
    let Some(ctx) = gpu() else { return };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&ctx.device, SIZE.0, SIZE.1, formats);
    let eye = Vec3::new(0.0, 5.0, 8.0);
    let camera = Camera::perspective(eye, Vec3::ZERO, Vec3::Y, 0.9, 4.0 / 3.0, 0.1, 80.0);
    let draw = |renderer: &mut Renderer, scene: &Scene| {
        renderer.render(&ctx.device, &ctx.queue, scene, &camera, &target);
        target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("readback target")
    };
    let differing = |a: &[u8], b: &[u8]| {
        let pixels = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0);
        pixels
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
            .count()
    };

    let mut renderer = Renderer::new(&ctx.device, formats);
    let mut before = Vec::new();
    for _ in 0..3 {
        before = draw(&mut renderer, first);
    }
    let mut fresh = Renderer::new(&ctx.device, formats);
    for frame in 0..3 {
        let want = draw(&mut fresh, second);
        assert!(
            differing(&before, &want) > 100,
            "{label}: the scenes must look different"
        );
        let got = draw(&mut renderer, second);
        let wrong = differing(&got, &want);
        assert_eq!(wrong, 0, "{label}, frame {frame}: {wrong} pixels are wrong");
    }
}

fn morphed(mesh: MeshData, shader: Option<ShaderMaterial>) -> Scene {
    let targets = slide(&mesh, 0.4);
    let geometry = Geometry::Custom(Arc::new(mesh));
    let mesh = match shader {
        Some(shader) => Mesh::from_shader(geometry, shader),
        None => Mesh::new(geometry, paint()),
    };
    let mut scene = stage();
    scene.add_mesh(mesh.with_morph_targets(targets, vec![1.0]));
    scene
}

#[test]
fn a_morphed_mesh_and_its_shadow_are_those_of_the_scene_drawn() {
    let first = morphed(hovering(BoxGeometry::cube(1.6)), None);
    let second = morphed(hovering(SphereGeometry::new(0.5, 24)), None);
    assert_second_is_drawn_as_itself("box, then sphere", &first, &second);
}

const FACING: &str = "
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.5 + 0.5 * normalize(in.world_normal), 1.0);
}
";

#[test]
fn a_morphed_custom_shader_mesh_is_that_of_the_scene_drawn() {
    let shader = || Some(ShaderMaterial::from_fragment(FACING));
    let first = morphed(hovering(BoxGeometry::cube(1.6)), shader());
    let second = morphed(hovering(SphereGeometry::new(0.5, 24)), shader());
    assert_second_is_drawn_as_itself("custom shader", &first, &second);
}

/// Two quads with as many vertices and indices, whose triangles join the corners differently.
#[test]
fn a_morphed_mesh_is_drawn_with_its_own_triangles() {
    let quad = |corners: [(f32, f32); 4], indices: [u16; 6]| {
        let vertices = corners.map(|(x, z)| Vertex {
            pos: [x, 1.5, z],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
        });
        MeshData::new(vertices.to_vec(), indices.to_vec())
    };
    let around = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];
    let rows = [(-2.0, 1.0), (0.0, 1.0), (-2.0, -1.0), (0.0, -1.0)];
    let first = morphed(quad(around, [0, 1, 2, 0, 2, 3]), None);
    let second = morphed(quad(rows, [0, 1, 2, 2, 1, 3]), None);
    assert_second_is_drawn_as_itself("other triangles", &first, &second);
}

/// One model put into two scenes, with one change of weights in each. It casts no shadow: what
/// shadow tiles know a skinned mesh by is not its morph generation.
#[test]
fn a_skinned_model_in_two_scenes_is_drawn_with_the_weights_of_each() {
    let mesh = hovering(BoxGeometry::cube(1.0));
    let (targets, vertex_count) = (slide(&mesh, 3.0), mesh.vertices.len());
    let model = SkinnedMesh::new(
        mesh,
        vec![[0; 4]; vertex_count],
        vec![[1.0, 0.0, 0.0, 0.0]; vertex_count],
        Skeleton::new(Vec::new(), Vec::new()),
        paint(),
    )
    .with_morph_targets(targets, vec![0.0])
    .with_cast_shadow(false);
    let posed = |weight: f32| {
        let mut scene = stage();
        let node = scene.add_skinned_mesh(model.clone());
        assert!(scene.set_morph_weights(node, &[weight]));
        scene
    };
    assert_second_is_drawn_as_itself("weights", &posed(-1.0), &posed(1.0));
}
