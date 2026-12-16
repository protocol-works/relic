//! GPU tests for baked lightmaps on skinned and VAT meshes: the same light, rectangle, intensity
//! and second UV set as on a regular mesh (see `lightmap.rs`).
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    Aabb, AmbientLight, Camera, DirectionalLight, Lightmap, NodeId, OrthographicCamera, Scene,
    Skeleton, SkinnedMesh, StandardMaterial, Texture2D, TextureFilter, TextureId, TextureWrap,
    VatMesh, VatSource, pack_vat_position_texture, plane_mesh,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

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

/// A scene whose only light is a white ambient light of `ambient` intensity, with the analytic
/// studio reflections switched off.
fn scene_with_ambient(ambient: f32) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, ambient))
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

/// The two deforming mesh kinds, each built as a square floor whose first UV set runs `u`
/// along `+X`.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Skinned,
    Vat,
}

const KINDS: [Kind; 2] = [Kind::Skinned, Kind::Vat];

/// Control points per side of the VAT floor.
const GRID: u32 = 4;

impl Kind {
    /// Adds a `2 × 2` floor that fills the view (see [`Self::add_tile`]).
    fn add_floor(
        self,
        scene: &mut Scene,
        lightmap: Option<Lightmap>,
        second_uv: Option<[f32; 2]>,
    ) -> NodeId {
        self.add_tile(scene, (0.0, 1.0), lightmap, second_uv)
    }

    /// Adds a floor centered on `x` that reaches `half` to each side, lit by `lightmap`, with
    /// every vertex or control point of its second UV set at `second_uv` when one is given.
    fn add_tile(
        self,
        scene: &mut Scene,
        at: (f32, f32),
        lightmap: Option<Lightmap>,
        second_uv: Option<[f32; 2]>,
    ) -> NodeId {
        match second_uv {
            Some(uv) => self.add_tile_with(scene, at, lightmap, Some(&|_| uv)),
            None => self.add_tile_with(scene, at, lightmap, None),
        }
    }

    /// Adds a `2 × 2` floor that fills the view, lit by the red and green halves of `map`
    /// through a second UV set that mirrors the first: green over `x < 0`, red over `x > 0`.
    fn add_mirrored_floor(self, scene: &mut Scene, map: TextureId) -> NodeId {
        let lightmap = Some(Lightmap::new(map));
        self.add_tile_with(scene, (0.0, 1.0), lightmap, Some(&mirrored))
    }

    /// [`Self::add_tile`] with a second UV set computed from the first UV of each vertex or
    /// control point.
    fn add_tile_with(
        self,
        scene: &mut Scene,
        (x, half): (f32, f32),
        lightmap: Option<Lightmap>,
        second_uvs: Option<&dyn Fn([f32; 2]) -> [f32; 2]>,
    ) -> NodeId {
        match self {
            Self::Skinned => {
                // No joints: the palette is identity, so the floor is placed by its vertices.
                let mut mesh = plane_mesh(half * 2.0, half * 2.0);
                for vertex in &mut mesh.vertices {
                    vertex.pos[0] += x;
                }
                if let Some(second) = second_uvs {
                    let uvs = mesh.vertices.iter().map(|v| second(v.uv)).collect();
                    mesh = mesh.with_lightmap_uvs(uvs);
                }
                let mut skin = SkinnedMesh::new(
                    mesh,
                    vec![[0; 4]; 4],
                    vec![[1.0, 0.0, 0.0, 0.0]; 4],
                    Skeleton::new(Vec::new(), Vec::new()),
                    white(),
                )
                .with_frustum_culled(false);
                skin.lightmap = lightmap;
                scene.add_skinned_mesh(skin)
            }
            Self::Vat => {
                let bounds = Aabb::new(Vec3::new(-1.0, -0.5, -1.0), Vec3::new(1.0, 0.5, 1.0));
                let points: Vec<Vec3> = control_point_uvs()
                    .map(|[u, v]| {
                        Vec3::new(x + (u * 2.0 - 1.0) * half, 0.0, (v * 2.0 - 1.0) * half)
                    })
                    .collect();
                let texture =
                    scene.add_texture(pack_vat_position_texture(GRID, GRID, bounds, &points));
                let source = VatSource::from_texture(texture, GRID, GRID, bounds);
                let mut sheet = VatMesh::new(source, white()).with_frustum_culled(false);
                if let Some(second) = second_uvs {
                    sheet = sheet.with_lightmap_uvs(control_point_uvs().map(second).collect());
                }
                sheet.lightmap = lightmap;
                scene.add_vat_mesh(sheet)
            }
        }
    }
}

/// The first UV of each control point of the VAT floor, row by row.
fn control_point_uvs() -> impl Iterator<Item = [f32; 2]> {
    let span = (GRID - 1) as f32;
    (0..GRID * GRID).map(move |i| [(i % GRID) as f32 / span, (i / GRID) as f32 / span])
}

/// A second UV that mirrors the first along `u`.
fn mirrored([u, v]: [f32; 2]) -> [f32; 2] {
    [1.0 - u, v]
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

fn set_lightmap(scene: &mut Scene, node: NodeId, lightmap: Option<Lightmap>) {
    if let Some(mut node) = scene.node_mut_by_id(node) {
        node.set_lightmap(lightmap);
    }
}

#[test]
fn a_lightmap_lights_an_otherwise_unlit_skinned_or_vat_floor_through_its_first_uvs() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    for kind in KINDS {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut scene = scene_with_ambient(0.0);
        let map = red_green_lightmap(&mut scene);
        let node = kind.add_floor(&mut scene, None, None);

        let unlit = render(&gpu, &mut renderer, &scene, &cam);
        assert_dark(
            unlit.at(&cam, -0.5, 0.0),
            &format!("{kind:?} without a lightmap"),
        );
        assert_dark(
            unlit.at(&cam, 0.5, 0.0),
            &format!("{kind:?} without a lightmap"),
        );

        // Without a second UV set the lightmap is read through the first one: u runs along +X.
        set_lightmap(&mut scene, node, Some(Lightmap::new(map)));
        let lit = render(&gpu, &mut renderer, &scene, &cam);
        assert_mostly(lit.at(&cam, -0.5, 0.0), 0, &format!("{kind:?}, red half"));
        assert_mostly(lit.at(&cam, 0.5, 0.0), 1, &format!("{kind:?}, green half"));

        // The rectangle places the whole floor in the green half of the atlas.
        let green = Lightmap::new(map).with_uv_rect([0.5, 0.0], [0.5, 1.0]);
        set_lightmap(&mut scene, node, Some(green));
        let placed = render(&gpu, &mut renderer, &scene, &cam);
        for x in [-0.5, 0.5] {
            assert_mostly(
                placed.at(&cam, x, 0.0),
                1,
                &format!("{kind:?} in the green rectangle"),
            );
        }

        set_lightmap(&mut scene, node, None);
        let removed = render(&gpu, &mut renderer, &scene, &cam);
        assert_dark(
            removed.at(&cam, 0.5, 0.0),
            &format!("{kind:?} after removal"),
        );
    }
}

#[test]
fn a_skinned_or_vat_lightmap_reads_the_second_uv_set_when_there_is_one() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    for kind in KINDS {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut scene = scene_with_ambient(0.0);
        let map = red_green_lightmap(&mut scene);
        // The second UV set puts the whole floor in the green texel; the first UV set would
        // show red over the left half.
        let lightmap = Some(Lightmap::new(map));
        kind.add_floor(&mut scene, lightmap, Some([0.75, 0.5]));

        let frame = render(&gpu, &mut renderer, &scene, &cam);
        for x in [-0.5, 0.5] {
            assert_mostly(frame.at(&cam, x, 0.0), 1, &format!("{kind:?} at x = {x}"));
        }
    }
}

#[test]
fn a_lightmap_adds_to_the_light_of_a_skinned_or_vat_mesh_and_scales_with_its_intensity() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    for kind in KINDS {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let frame_with = |renderer: &mut Renderer, intensity: Option<f32>, second_uvs: bool| {
            let mut scene = scene_with_ambient(0.3);
            let grey = scene
                .add_texture(Texture2D::from_rgba8(1, 1, vec![60, 60, 60, 255]).with_srgb(false));
            let lightmap = intensity.map(|i| Lightmap::new(grey).with_intensity(i));
            kind.add_floor(&mut scene, lightmap, second_uvs.then_some([0.5, 0.5]));
            render(&gpu, renderer, &scene, &cam).at(&cam, 0.3, 0.2)
        };

        let plain = frame_with(&mut renderer, None, false);
        assert!(
            plain[0] > 20.0,
            "{kind:?} is lit by the ambient light: {plain:?}"
        );
        // A second UV set alone, or a lightmap switched off, changes nothing.
        assert_eq!(
            frame_with(&mut renderer, None, true),
            plain,
            "{kind:?}, unused UV set"
        );
        assert_eq!(
            frame_with(&mut renderer, Some(0.0), true),
            plain,
            "{kind:?}, intensity 0"
        );

        let baked = frame_with(&mut renderer, Some(1.0), false);
        let boosted = frame_with(&mut renderer, Some(3.0), false);
        assert!(
            baked[0] > plain[0] + 15.0 && boosted[0] > baked[0] + 15.0,
            "{kind:?}: expected {plain:?} < {baked:?} < {boosted:?}"
        );
    }
}

#[test]
fn a_lightmapped_skinned_or_vat_mesh_leaves_its_unlit_twin_dark() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    for kind in KINDS {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut scene = scene_with_ambient(0.0);
        let map = red_green_lightmap(&mut scene);
        // Two floors of one shape side by side; only the left one is lightmapped.
        let red = Some(Lightmap::new(map));
        kind.add_tile(&mut scene, (-0.5, 0.4), red, Some([0.25, 0.5]));
        kind.add_tile(&mut scene, (0.5, 0.4), None, Some([0.25, 0.5]));

        let frame = render(&gpu, &mut renderer, &scene, &cam);
        assert_mostly(
            frame.at(&cam, -0.5, 0.0),
            0,
            &format!("{kind:?}, lightmapped"),
        );
        assert_dark(
            frame.at(&cam, 0.5, 0.0),
            &format!("{kind:?}, twin without a lightmap"),
        );
    }
}

/// Asserts that `frame` shows channel `left` over `x < 0` and `right` over `x > 0`, sampled
/// well inside each half and close to its ends.
fn assert_halves(frame: &Frame, cam: &Camera, (left, right): (usize, usize), what: &str) {
    for x in [-0.9, -0.5, -0.15] {
        assert_mostly(frame.at(cam, x, 0.3), left, &format!("{what}, x = {x}"));
    }
    for x in [0.15, 0.5, 0.9] {
        assert_mostly(frame.at(cam, x, 0.3), right, &format!("{what}, x = {x}"));
    }
}

const RED: usize = 0;
const GREEN: usize = 1;

// The tests above give every vertex one UV, which a stream uploaded in the wrong order or left
// over from another mesh would satisfy too. These read a second UV set that differs per vertex.

#[test]
fn a_second_uv_set_that_differs_per_vertex_is_read_vertex_by_vertex() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    for kind in KINDS {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut scene = scene_with_ambient(0.0);
        let map = red_green_lightmap(&mut scene);
        let node = kind.add_mirrored_floor(&mut scene, map);
        // A VAT floor is drawn finer than its control grid, so its UVs are interpolated.
        if let Some(sheet) = scene.vat_mesh_mut(node) {
            sheet.subdivision = 2;
        }

        let frame = render(&gpu, &mut renderer, &scene, &cam);
        assert_halves(&frame, &cam, (GREEN, RED), &format!("{kind:?}, mirrored"));
    }
}

#[test]
fn a_skinned_floor_follows_a_base_mesh_replaced_by_one_with_other_lightmap_uvs() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene_with_ambient(0.0);
    let map = red_green_lightmap(&mut scene);
    let node = Kind::Skinned.add_mirrored_floor(&mut scene, map);
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (GREEN, RED), "mirrored");

    // The new base mesh has no second UV set: the lightmap falls back to the first.
    let replace = |scene: &mut Scene, mesh| {
        scene.skinned_mesh_mut(node).unwrap().base_mesh = Arc::new(mesh);
    };
    replace(&mut scene, plane_mesh(2.0, 2.0));
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (RED, GREEN), "without a second UV set");

    replace(
        &mut scene,
        plane_mesh(2.0, 2.0).with_lightmap_uvs(vec![[0.75, 0.5]; 4]),
    );
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (GREEN, GREEN), "all in the green texel");
}

#[test]
fn a_vat_floor_follows_a_second_uv_set_that_is_replaced_or_removed() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene_with_ambient(0.0);
    let map = red_green_lightmap(&mut scene);
    let node = Kind::Vat.add_mirrored_floor(&mut scene, map);
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (GREEN, RED), "mirrored");

    // A finer grid needs the same set interpolated to more vertices.
    scene.vat_mesh_mut(node).unwrap().subdivision = 3;
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (GREEN, RED), "mirrored, finer grid");

    let replace = |scene: &mut Scene, uvs: Vec<[f32; 2]>| {
        scene.vat_mesh_mut(node).unwrap().lightmap_uvs = Arc::from(uvs);
    };
    replace(&mut scene, vec![[0.75, 0.5]; (GRID * GRID) as usize]);
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (GREEN, GREEN), "all in the green texel");

    // Without a second UV set the lightmap falls back to the grid's own UVs.
    replace(&mut scene, Vec::new());
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (RED, GREEN), "without a second UV set");
}

#[test]
fn a_vat_lightmap_shows_again_after_a_pause_longer_than_the_eviction_horizon() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene_with_ambient(0.0);
    let map = red_green_lightmap(&mut scene);
    let node = Kind::Vat.add_mirrored_floor(&mut scene, map);
    render(&gpu, &mut renderer, &scene, &cam);

    // Long enough without its lightmap for the renderer to drop the floor's UV stream.
    set_lightmap(&mut scene, node, None);
    for _ in 0..300 {
        render(&gpu, &mut renderer, &scene, &cam);
    }
    set_lightmap(&mut scene, node, Some(Lightmap::new(map)));
    let frame = render(&gpu, &mut renderer, &scene, &cam);
    assert_halves(&frame, &cam, (GREEN, RED), "mirrored, after the pause");
}

#[test]
fn ambient_occlusion_dims_the_lightmap_of_a_skinned_or_vat_mesh() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();
    for kind in KINDS {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut scene = scene_with_ambient(0.0);
        let grey = scene
            .add_texture(Texture2D::from_rgba8(1, 1, vec![200, 200, 200, 255]).with_srgb(false));
        let half_occluded = scene
            .add_texture(Texture2D::from_rgba8(1, 1, vec![128, 128, 128, 255]).with_srgb(false));
        let node = kind.add_floor(&mut scene, Some(Lightmap::new(grey)), None);
        let open = render(&gpu, &mut renderer, &scene, &cam).at(&cam, 0.3, 0.2);

        // The lightmap is the only light, so anything the occlusion removes is baked light.
        let material = white().with_ao_map(half_occluded);
        match kind {
            Kind::Skinned => scene.skinned_mesh_mut(node).unwrap().material = material,
            Kind::Vat => scene.vat_mesh_mut(node).unwrap().material = material,
        }
        let occluded = render(&gpu, &mut renderer, &scene, &cam).at(&cam, 0.3, 0.2);
        assert!(
            open[0] > 60.0 && occluded[0] < open[0] - 25.0 && occluded[0] > 12.0,
            "{kind:?}: expected {occluded:?} dimmer than {open:?} but not black"
        );
    }
}
