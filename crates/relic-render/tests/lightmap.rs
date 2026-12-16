//! GPU tests for baked lightmaps: a texture read through a mesh's lightmap UVs and added to the
//! diffuse light the mesh receives.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, Camera, DirectionalLight, Geometry, Lightmap, LightmapFilter, Mesh, MorphTarget,
    OrthographicCamera, PlaneGeometry, Scene, StandardMaterial, Texture2D, TextureFilter,
    TextureId, TextureWrap, plane_mesh,
};
use relic_render::{
    GpuContext, GpuFilterMode, GpuTexture2D, GpuTextureDesc, GpuWrapMode, InstanceData,
    InstancedMeshPass, Lighting, LightmapBinding, LightmapParams, MeshPipelineKey, OffscreenTarget,
    Renderer, TargetFormats, wgpu,
};

const W: u32 = 128;
const H: u32 = 128;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Looks straight down at a `2 × 2` floor that fills the view.
fn camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// A scene with every built-in light and the analytic studio reflections switched off, so the
/// floor shows only its baked light.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

/// A `2 × 1` lightmap: red light over the `u < 0.5` half, green light over the other.
fn red_green_lightmap(scene: &mut Scene) -> TextureId {
    let texels = vec![200, 0, 0, 255, 0, 200, 0, 255];
    scene.add_texture(
        Texture2D::from_rgba8(2, 1, texels)
            .with_srgb(false)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge),
    )
}

fn white() -> StandardMaterial {
    StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0).with_rim(0.0)
}

fn floor(geometry: impl Into<Geometry>) -> Mesh {
    Mesh::new(geometry.into(), white())
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    /// Color at the projection of the floor point `(x, 0, z)`.
    fn at(&self, camera: &Camera, x: f32, z: f32) -> [f32; 3] {
        let [sx, sy] = camera
            .project_to_screen(Vec3::new(x, 0.0, z), W as f32, H as f32)
            .expect("point projects on screen");
        let i = (((sy as u32).min(H - 1) * W + (sx as u32).min(W - 1)) * 4) as usize;
        [
            f32::from(self.rgba[i]),
            f32::from(self.rgba[i + 1]),
            f32::from(self.rgba[i + 2]),
        ]
    }
}

fn render(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene, cam: &Camera) -> Frame {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, scene, cam, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    Frame { rgba }
}

fn assert_mostly(p: [f32; 3], channel: usize, what: &str) {
    for c in 0..3 {
        if c != channel {
            assert!(
                p[channel] > p[c] + 60.0,
                "{what}: expected channel {channel} to dominate, got {p:?}"
            );
        }
    }
}

fn assert_dark(p: [f32; 3], what: &str) {
    assert!(
        p.iter().all(|&c| c < 12.0),
        "{what}: expected black, got {p:?}"
    );
}

#[test]
fn lightmap_lights_an_otherwise_unlit_floor_through_its_uvs() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    let map = red_green_lightmap(&mut scene);
    let node = scene.add_mesh(floor(PlaneGeometry::new(2.0, 2.0)));

    let unlit = render(&gpu, &mut renderer, &scene, &cam);
    assert_dark(unlit.at(&cam, -0.5, 0.0), "floor without a lightmap");

    // Without a second UV set the lightmap is read through the first one: u runs along +X.
    if let Some(mut floor) = scene.node_mut_by_id(node) {
        floor.set_lightmap(Some(Lightmap::new(map)));
    }
    let lit = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(lit.at(&cam, -0.5, 0.0), 0, "red half of the lightmap");
    assert_mostly(lit.at(&cam, 0.5, 0.0), 1, "green half of the lightmap");

    // Removing it returns the floor to darkness.
    if let Some(mut floor) = scene.node_mut_by_id(node) {
        floor.set_lightmap(None);
    }
    let removed = render(&gpu, &mut renderer, &scene, &cam);
    assert_dark(
        removed.at(&cam, 0.5, 0.0),
        "floor after its lightmap was removed",
    );
}

#[test]
fn lightmap_reads_the_second_uv_set_and_leaves_material_maps_on_the_first() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    let map = red_green_lightmap(&mut scene);
    // The albedo map follows the first UV set: blue over u < 0.5, white over the rest.
    let albedo = scene.add_texture(
        Texture2D::from_rgba8(2, 1, vec![0, 0, 255, 255, 255, 255, 255, 255])
            .with_filter(TextureFilter::Nearest),
    );
    // Every vertex's lightmap UV sits in the green texel, whatever its first UV says.
    let mesh = plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.75, 0.5]; 4]);
    scene.add_mesh(
        Mesh::new(Geometry::custom(mesh), white().with_albedo_map(albedo))
            .with_lightmap(Lightmap::new(map)),
    );

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    // Green light on a blue surface reflects nothing; on the white half it shows green.
    assert_dark(frame.at(&cam, -0.5, 0.0), "green light on the blue half");
    assert_mostly(frame.at(&cam, 0.5, 0.0), 1, "green light on the white half");
}

#[test]
fn meshes_sharing_a_geometry_each_read_their_own_rectangle_of_an_atlas() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    let map = red_green_lightmap(&mut scene);
    let left_half = Lightmap::new(map).with_uv_rect([0.0, 0.0], [0.5, 1.0]);
    let right_half = Lightmap::new(map).with_uv_rect([0.5, 0.0], [0.5, 1.0]);
    // Two tiles of one geometry, drawn as two instances of the same batch.
    scene.add_mesh(
        floor(PlaneGeometry::new(0.8, 0.8))
            .with_position(Vec3::new(-0.5, 0.0, 0.0))
            .with_lightmap(right_half),
    );
    scene.add_mesh(
        floor(PlaneGeometry::new(0.8, 0.8))
            .with_position(Vec3::new(0.5, 0.0, 0.0))
            .with_lightmap(left_half),
    );

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    // The atlas rectangle travels with each instance, so the two tiles are still one draw.
    assert_eq!(renderer.stats().draw_calls, 1, "tiles share one batch");
    for dx in [-0.3, 0.3] {
        assert_mostly(
            frame.at(&cam, -0.5 + dx, 0.0),
            1,
            "tile in the green rectangle",
        );
        assert_mostly(
            frame.at(&cam, 0.5 + dx, 0.0),
            0,
            "tile in the red rectangle",
        );
    }
}

#[test]
fn lightmap_intensity_scales_the_baked_light_and_lit_neighbours_are_unaffected() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let build = |intensity: f32| {
        let mut scene = dark_scene();
        let grey =
            scene.add_texture(Texture2D::from_rgba8(1, 1, vec![60, 60, 60, 255]).with_srgb(false));
        scene.add_mesh(
            floor(PlaneGeometry::new(0.8, 0.8))
                .with_position(Vec3::new(-0.5, 0.0, 0.0))
                .with_lightmap(Lightmap::new(grey).with_intensity(intensity)),
        );
        // The same geometry and material without a lightmap stays dark beside it.
        scene.add_mesh(floor(PlaneGeometry::new(0.8, 0.8)).with_position(Vec3::new(0.5, 0.0, 0.0)));
        scene
    };

    let dim = render(&gpu, &mut renderer, &build(1.0), &cam);
    let bright = render(&gpu, &mut renderer, &build(3.0), &cam);
    let off = render(&gpu, &mut renderer, &build(0.0), &cam);

    let dim_px = dim.at(&cam, -0.5, 0.0)[1];
    let bright_px = bright.at(&cam, -0.5, 0.0)[1];
    assert!(dim_px > 20.0, "baked light is visible, got {dim_px}");
    assert!(
        bright_px > dim_px + 30.0,
        "higher intensity is brighter: {bright_px} vs {dim_px}"
    );
    assert_dark(off.at(&cam, -0.5, 0.0), "lightmap at intensity zero");
    assert_dark(dim.at(&cam, 0.5, 0.0), "neighbour without a lightmap");
    assert_dark(bright.at(&cam, 0.5, 0.0), "neighbour without a lightmap");
}

#[test]
fn a_bicubic_lightmap_is_smooth_across_texels_unless_its_texture_asks_for_nearest() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    // Eight texels across the floor, dark on the left half and lit on the right.
    let build = |filter: LightmapFilter, texture_filter: TextureFilter| {
        let mut scene = dark_scene();
        let texels: Vec<u8> = (0..8)
            .flat_map(|i| if i < 4 { [0, 0, 0, 255] } else { [255; 4] })
            .collect();
        let step = scene.add_texture(
            Texture2D::from_rgba8(8, 1, texels)
                .with_srgb(false)
                .with_filter(texture_filter)
                .with_wrap(TextureWrap::ClampToEdge),
        );
        let lightmap = Lightmap::new(step).with_filter(filter);
        scene.add_mesh(floor(PlaneGeometry::new(2.0, 2.0)).with_lightmap(lightmap));
        scene
    };
    // The floor at `x` under each filter, all from one renderer.
    let mut read = |filter, texture_filter, x: f32| {
        let scene = build(filter, texture_filter);
        render(&gpu, &mut renderer, &scene, &cam).at(&cam, x, 0.0)
    };
    // Three quarters of the way from the centre of the third texel to the fourth, both dark:
    // a bilinear read blends only those two, the B-spline also reaches the first lit texel.
    let edge = 3.25 / 4.0 - 1.0;
    assert_dark(
        read(LightmapFilter::Texture, TextureFilter::Linear, edge),
        "bilinear",
    );
    let bicubic = read(LightmapFilter::Bicubic, TextureFilter::Linear, edge);
    assert!(
        bicubic.iter().all(|&c| c > 30.0),
        "the B-spline reaches the lit texel, got {bicubic:?}"
    );
    // Deep inside the lit half, both reads agree.
    let bilinear_lit = read(LightmapFilter::Texture, TextureFilter::Linear, 0.6);
    let bicubic_lit = read(LightmapFilter::Bicubic, TextureFilter::Linear, 0.6);
    for (a, b) in bilinear_lit.iter().zip(bicubic_lit) {
        assert!(
            (a - b).abs() <= 2.0,
            "lit half: {bilinear_lit:?} vs {bicubic_lit:?}"
        );
    }
    // Blending bilinear reads needs a bilinear sampler: a nearest texture is read as it is.
    // A quarter texel short of the lit half, its four reads would fall on both halves.
    let last_dark = 3.75 / 4.0 - 1.0;
    assert_dark(
        read(LightmapFilter::Bicubic, TextureFilter::Nearest, last_dark),
        "bicubic over a nearest texture",
    );

    // Switching the filter of a lightmap already drawn rewrites its uniform in place.
    let mut scene = build(LightmapFilter::Bicubic, TextureFilter::Linear);
    let (node, lightmap) = {
        let entry = &scene.meshes()[0];
        (
            entry.node,
            entry.lightmap.expect("the floor is lightmapped"),
        )
    };
    let smooth = render(&gpu, &mut renderer, &scene, &cam).at(&cam, edge, 0.0);
    assert!(smooth.iter().all(|&c| c > 30.0), "bicubic, got {smooth:?}");
    if let Some(mut floor) = scene.node_mut_by_id(node) {
        floor.set_lightmap(Some(lightmap.with_filter(LightmapFilter::Texture)));
    }
    let switched = render(&gpu, &mut renderer, &scene, &cam).at(&cam, edge, 0.0);
    assert_dark(switched, "switched back to bilinear");
}

#[test]
fn lightmap_is_read_with_its_own_sampler_not_the_material_maps_one() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    // Clamped: past its right edge the lightmap stays green.
    let map = red_green_lightmap(&mut scene);
    // The albedo map repeats, which is the sampler the material's own maps are read with.
    let albedo = scene.add_texture(Texture2D::from_rgba8(1, 1, vec![255; 4]));
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(2.0, 2.0),
            white().with_albedo_map(albedo),
        )
        // Lightmap u runs 0..3 across the floor, so most of it lies past the texture's edge.
        .with_lightmap(Lightmap::new(map).with_uv_transform([3.0, 1.0], [0.0, 0.0])),
    );

    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(
        frame.at(&cam, -0.9, 0.0),
        0,
        "u = 0.15, inside the red texel",
    );
    // u = 1.2 and u = 2.2: a repeating sampler would wrap both back onto the red texel.
    assert_mostly(frame.at(&cam, -0.2, 0.0), 1, "clamped past the edge");
    assert_mostly(frame.at(&cam, 0.47, 0.0), 1, "clamped past the edge");
}

#[test]
fn meshes_sharing_every_texture_keep_their_own_intensity_as_it_changes() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    let grey =
        scene.add_texture(Texture2D::from_rgba8(1, 1, vec![40, 40, 40, 255]).with_srgb(false));
    let tile = |x: f32, intensity: f32| {
        floor(PlaneGeometry::new(0.8, 0.8))
            .with_position(Vec3::new(x, 0.0, 0.0))
            .with_lightmap(Lightmap::new(grey).with_intensity(intensity))
    };
    let left = scene.add_mesh(tile(-0.5, 1.0));
    scene.add_mesh(tile(0.5, 4.0));

    let level = |frame: &Frame, x: f32| frame.at(&cam, x, 0.0)[1];
    let first = render(&gpu, &mut renderer, &scene, &cam);
    assert!(
        level(&first, 0.5) > level(&first, -0.5) + 30.0,
        "the tile at intensity 4 is brighter than the one at 1"
    );

    // Fade the left tile up over several frames, as an animation would.
    let mut last = level(&first, -0.5);
    for intensity in [2.0, 3.0, 6.0] {
        if let Some(mut node) = scene.node_mut_by_id(left) {
            node.set_lightmap(Some(Lightmap::new(grey).with_intensity(intensity)));
        }
        let frame = render(&gpu, &mut renderer, &scene, &cam);
        let now = level(&frame, -0.5);
        assert!(
            now > last + 10.0,
            "intensity {intensity} is brighter: {now} vs {last}"
        );
        assert!(
            (level(&frame, 0.5) - level(&first, 0.5)).abs() < 2.0,
            "the other tile keeps its own intensity"
        );
        last = now;
    }
}

#[test]
fn morphing_a_lightmapped_mesh_keeps_its_second_uv_set() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    let map = red_green_lightmap(&mut scene);
    // First UVs would read red on the left half; the second set puts every vertex in green.
    let mesh = plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.75, 0.5]; 4]);
    let slide = MorphTarget::new("slide", vec![[0.0, 0.0, 0.2]; 4]);
    let node = scene.add_mesh(
        floor(Geometry::custom(mesh))
            .with_morph_targets(vec![slide], vec![0.5])
            .with_lightmap(Lightmap::new(map)),
    );

    // Each weight uploads new vertices into the batch; the lightmap UVs must follow them.
    for weight in [0.5, 1.0, 0.25] {
        assert!(scene.set_morph_weights(node, &[weight]));
        let frame = render(&gpu, &mut renderer, &scene, &cam);
        assert_mostly(
            frame.at(&cam, -0.5, 0.0),
            1,
            "left half of the morphed floor",
        );
        assert_mostly(
            frame.at(&cam, 0.5, 0.0),
            1,
            "right half of the morphed floor",
        );
    }

    // Swapping in a mesh whose second UV set sits in the red texel reuses the same batch, so
    // its lightmap UV stream has to be rewritten along with the vertices.
    let moved = plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.25, 0.5]; 4]);
    if let Some(mut floor) = scene.node_mut_by_id(node) {
        floor.set_geometry(Geometry::custom(moved));
    }
    assert!(scene.set_morph_weights(node, &[0.75]));
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(frame.at(&cam, -0.5, 0.0), 0, "floor after its UVs changed");
    assert_mostly(frame.at(&cam, 0.5, 0.0), 0, "floor after its UVs changed");
}

#[test]
fn morphing_a_lightmapped_mesh_without_a_second_uv_set_reads_its_first() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let cam = camera();

    let mut scene = dark_scene();
    let map = red_green_lightmap(&mut scene);
    // No second UV set: the floor's own UVs put its left half in red and its right in green.
    let slide = MorphTarget::new("slide", vec![[0.0, 0.0, 0.2]; 4]);
    let node = scene.add_mesh(
        floor(Geometry::custom(plane_mesh(2.0, 2.0)))
            .with_morph_targets(vec![slide], vec![0.5])
            .with_lightmap(Lightmap::new(map)),
    );

    // Every weight rewrites the lightmap UV stream; it must be refilled from the first UV set,
    // or the whole floor would read the one texel at the origin.
    for weight in [0.5, 1.0, 0.25] {
        assert!(scene.set_morph_weights(node, &[weight]));
        let frame = render(&gpu, &mut renderer, &scene, &cam);
        assert_mostly(frame.at(&cam, -0.5, 0.0), 0, "left half, first UV set");
        assert_mostly(frame.at(&cam, 0.5, 0.0), 1, "right half, first UV set");
    }
}

#[test]
fn a_standalone_pass_reads_its_second_uv_set_once_asked_for_the_stream() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();
    let cam = camera();
    // First UVs would read red on the left half; the second set puts every vertex in green.
    let mesh = plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.75, 0.5]; 4]);
    let mut pass = InstancedMeshPass::new(&gpu.device, formats, &mesh, 1);
    // Without the renderer nothing else asks for the stream, and the pass would read every
    // lightmap UV as zero: the red texel.
    pass.ensure_lightmap_uvs(&gpu.device, &mesh);

    let mut desc = GpuTextureDesc::new(2, 1, false);
    desc.wrap = GpuWrapMode::ClampToEdge;
    desc.filter = GpuFilterMode::Nearest;
    let texels = [200, 0, 0, 255, 0, 200, 0, 255];
    let lightmap = GpuTexture2D::from_rgba8(&gpu.device, &gpu.queue, desc, &texels);
    let params = LightmapParams::new(&gpu.device, 1.0);
    let material = pass
        .default_textures()
        .create_lightmapped_material_bind_group(
            &gpu.device,
            None,
            [None; 5],
            Some(LightmapBinding::new(&lightmap, &params)),
        );

    let unlit = Lighting {
        ambient: 0.0,
        diffuse: 0.0,
        specular: 0.0,
        rim_light: 0.0,
        ..Lighting::default()
    };
    let floor = InstanceData::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, [1.0, 1.0, 1.0]);
    pass.upload(&gpu.queue, &cam, &unlit, &[floor]);

    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut draw = target.begin(&mut encoder, wgpu::Color::BLACK);
        pass.draw_styled(&mut draw, MeshPipelineKey::OPAQUE, Some(&material), 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    let frame = Frame {
        rgba: target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
    };
    assert_mostly(
        frame.at(&cam, -0.5, 0.0),
        1,
        "left half of the standalone floor",
    );
    assert_mostly(
        frame.at(&cam, 0.5, 0.0),
        1,
        "right half of the standalone floor",
    );
}
