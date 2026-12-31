//! GPU tests for what a [`ColorHook`] makes of instanced, vertex-animated and skinned meshes: in
//! every shading profile, with and without half floats, and in every output of the renderer.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, Camera, ColorHookValues, DirectionalLight, Fog, Geometry, GeometryVideo,
    GeometryVideoConfig, Mesh, OrthographicCamera, PlaneGeometry, Scene, ShadowMaterial, Skeleton,
    SkinnedMesh, SkinningMode, StandardMaterial, Texture2D, VatMesh, box_mesh,
};
use relic_render::{
    ColorHook, EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig,
    Renderer, TargetFormats, ToneMapping,
};

const W: u32 = 128;
const H: u32 = 128;

/// Where the grey copy of an object stands, and the coloured one.
const GREY: Vec3 = Vec3::new(-0.5, 0.0, 0.0);
const COLOURED: Vec3 = Vec3::new(0.5, 0.0, 0.0);

/// Grey outside the sphere around `values[0].xyz` with the radius `values[0].w`, and untouched
/// inside.
const REGION: &str = "
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let sphere = color_hook_data.values[0];
    return vec4<f32>(step(distance(p, sphere.xyz), sphere.w), 0.0, 0.0, 0.0);
}
fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return mix(vec3<f32>(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722))), rgb, at.x);
}";
const IDENTITY: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";
const HALF: &str =
    "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb * 0.5; }";

/// The region around [`COLOURED`] that covers the object there.
fn region() -> ColorHookValues {
    ColorHookValues::new([COLOURED.extend(0.9).to_array()])
}

/// How a frame leaves the renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Output {
    /// Display-referred, as [`Renderer::render`] draws by default.
    Display,
    /// Exposed and tone-mapped in the forward shaders, as a headset draws.
    Direct,
    /// Linear radiance into an [`EffectComposer`].
    Composer,
}

struct Frame(Vec<u8>);

impl Frame {
    /// Colour at the projection of the world point `point`.
    fn at(&self, camera: &Camera, point: Vec3) -> [i32; 3] {
        let [sx, sy] = camera
            .project_to_screen(point, W as f32, H as f32)
            .expect("point projects on screen");
        let i = (((sy as u32).min(H - 1) * W + (sx as u32).min(W - 1)) * 4) as usize;
        [0, 1, 2].map(|c| i32::from(self.0[i + c]))
    }

    fn most_difference(&self, other: &Self) -> u8 {
        let pairs = self.0.iter().zip(&other.0);
        pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
    }
}

fn is_grey(p: [i32; 3]) -> bool {
    let (min, max) = (p.iter().min().unwrap_or(&0), p.iter().max().unwrap_or(&0));
    max - min <= 2 && *max > 8
}

fn is_coloured(p: [i32; 3]) -> bool {
    p[0] > p[1] + 40 && p[0] > p[2] + 40
}

/// The devices without and with half floats that this machine has.
fn gpus() -> Vec<(bool, GpuContext)> {
    let mut gpus = Vec::new();
    for shader_f16 in [false, true] {
        let options = GpuContextOptions::new().with_shader_f16(shader_f16);
        match GpuContext::headless_with(options) {
            Ok(gpu) if relic_render::supports_shader_f16(&gpu.device) == shader_f16 => {
                gpus.push((shader_f16, gpu));
            }
            Ok(_) => eprintln!("skipping half floats: not supported"),
            Err(e) => eprintln!("skipping GPU test: {e}"),
        }
    }
    gpus
}

/// Draws scenes one after another with one renderer, for one output.
struct Painter<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: Option<EffectComposer>,
    target: OffscreenTarget,
}

impl<'a> Painter<'a> {
    fn new(gpu: &'a GpuContext, output: Output, exposure: f32, hook: Option<&str>) -> Self {
        let formats = TargetFormats::default();
        let composer = (output == Output::Composer).then(|| {
            let config = PostProcessConfig::new()
                .without_ssao()
                .without_bloom()
                .without_fxaa()
                .with_tone_mapping(ToneMapping::None)
                .with_exposure(exposure);
            EffectComposer::with_config(&gpu.device, W, H, formats.samples, config)
        });
        let formats_drawn = composer.as_ref().map_or(formats, |c| c.hdr_formats());
        let mut renderer = Renderer::new(&gpu.device, formats_drawn);
        if output == Output::Direct {
            renderer.set_direct_exposure(exposure);
        }
        renderer.set_color_hook(hook.map(|wgsl| ColorHook::new(wgsl).expect("a valid hook")));
        Self {
            gpu,
            renderer,
            composer,
            target: OffscreenTarget::new(&gpu.device, W, H, formats),
        }
    }

    fn draw(&mut self, scene: &Scene, camera: &Camera) -> Frame {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let target = &self.target;
        match &mut self.composer {
            Some(composer) => self
                .renderer
                .render_with_composer(composer, device, queue, scene, camera, target),
            None => self.renderer.render(device, queue, scene, camera, target),
        }
        Frame(target.read_rgba(device, queue).expect("readback"))
    }
}

/// Looks straight down at the `x, z` square from `-1` to `1`, from six units above it.
fn camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

const TO_LIGHT: Vec3 = Vec3::new(1.0, 1.0, 0.4);

fn lit_scene() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.6))
        .with_directional_light(DirectionalLight::new(TO_LIGHT, 1.0))
}

const RED: [f32; 3] = [0.7, 0.03, 0.02];

fn red() -> StandardMaterial {
    StandardMaterial::new(RED, 0.0, 0.8).with_rim(0.0)
}

fn white() -> StandardMaterial {
    StandardMaterial::new([1.0; 3], 0.0, 0.8).with_rim(0.0)
}

/// `material` shown in its own colour without any light.
fn unlit(material: StandardMaterial) -> StandardMaterial {
    StandardMaterial {
        emissive: -1.0,
        ..material
    }
}

fn red_texture() -> Texture2D {
    Texture2D::from_rgba8(1, 1, vec![220, 20, 16, 255])
}

/// A tile of `material` over `at`.
fn tile(at: Vec3, material: StandardMaterial) -> Mesh {
    Mesh::new(PlaneGeometry::new(0.6, 0.6), material).with_position(at)
}

/// Adds one object at a place.
type Add = Box<dyn Fn(&mut Scene, Vec3)>;

fn tiles_of(material: StandardMaterial) -> Add {
    Box::new(move |scene, at| {
        scene.add_mesh(tile(at, material));
    })
}

fn mapped_tiles_of(material: StandardMaterial) -> Add {
    Box::new(move |scene, at| {
        let map = scene.add_texture(red_texture());
        scene.add_mesh(tile(at, material.with_map(map)));
    })
}

/// Glass over something bright, so that most of what it shows stands behind it.
fn panes_of(material: StandardMaterial) -> Add {
    Box::new(move |scene, at| {
        scene.add_mesh(tile(at - Vec3::Y * 0.3, unlit(white())));
        scene.add_mesh(tile(at, material));
    })
}

fn slab_at(at: Vec3, material: StandardMaterial) -> SkinnedMesh {
    // No joints: the palette is the identity, so the vertices place the slab.
    let mut slab = box_mesh(Vec3::new(0.6, 0.1, 0.6));
    for vertex in &mut slab.vertices {
        vertex.pos[0] += at.x;
    }
    let count = slab.vertices.len();
    let weights = vec![[1.0, 0.0, 0.0, 0.0]; count];
    let skeleton = Skeleton::new(Vec::new(), Vec::new());
    SkinnedMesh::new(slab, vec![[0; 4]; count], weights, skeleton, material)
        .with_frustum_culled(false)
}

fn slabs_of(material: StandardMaterial) -> Add {
    Box::new(move |scene, at| {
        scene.add_skinned_mesh(slab_at(at, material));
    })
}

fn dual_quaternion_slabs_of(material: StandardMaterial) -> Add {
    Box::new(move |scene, at| {
        let slab = slab_at(at, material).with_skinning_mode(SkinningMode::DualQuaternion);
        scene.add_skinned_mesh(slab);
    })
}

/// What single-pass stereo draws as well.
fn opaque_kinds() -> Vec<(&'static str, Add)> {
    vec![
        ("lean untextured", tiles_of(red())),
        ("lean textured", mapped_tiles_of(white())),
        (
            "lean cutout",
            mapped_tiles_of(white().with_alpha_cutoff(0.5)),
        ),
        (
            "translucent",
            tiles_of(red().with_translucency(0.5, 0xffffff)),
        ),
        ("coated", tiles_of(red().with_clearcoat(0.6, 0.3))),
        ("full", tiles_of(red().with_iridescence(0.05, 1.3))),
        ("unlit", tiles_of(unlit(red()))),
        ("unlit textured", mapped_tiles_of(unlit(white()))),
        (
            "unlit cutout",
            mapped_tiles_of(unlit(white()).with_alpha_cutoff(0.5)),
        ),
        (
            "unlit coated",
            tiles_of(unlit(red()).with_clearcoat(0.6, 0.3)),
        ),
        ("blended", tiles_of(red().with_opacity(0.8))),
        ("skinned", slabs_of(red())),
        ("skinned full", slabs_of(red().with_clearcoat(0.6, 0.3))),
        ("skinned cutout", slabs_of(red().with_alpha_cutoff(0.5))),
        ("skinned unlit", slabs_of(unlit(red()))),
        (
            "skinned unlit cutout",
            slabs_of(unlit(red()).with_alpha_cutoff(0.5)),
        ),
        ("dual quaternion", dual_quaternion_slabs_of(red())),
        (
            "dual quaternion full",
            dual_quaternion_slabs_of(red().with_clearcoat(0.6, 0.3)),
        ),
        (
            "dual quaternion cutout",
            dual_quaternion_slabs_of(red().with_alpha_cutoff(0.5)),
        ),
        (
            "dual quaternion unlit",
            dual_quaternion_slabs_of(unlit(red())),
        ),
    ]
}

fn kinds() -> Vec<(&'static str, Add)> {
    let glass = StandardMaterial::new([0.9, 0.05, 0.04], 0.0, 0.2)
        .with_rim(0.0)
        .with_transmission(0.9, 1.5)
        .with_thickness(0.05);
    // Its colour comes from the volume alone.
    let volume = StandardMaterial::new([1.0; 3], 0.0, 0.2)
        .with_rim(0.0)
        .with_transmission(0.9, 1.5)
        .with_thickness(0.5)
        .with_attenuation(0xff3020, 0.2);
    let mut kinds = opaque_kinds();
    kinds.extend([
        ("lean glass", panes_of(glass)),
        ("lean glass with a volume", panes_of(volume)),
        ("full glass", panes_of(glass.with_iridescence(0.05, 1.3))),
        (
            "full glass with a volume",
            panes_of(volume.with_iridescence(0.05, 1.3)),
        ),
    ]);
    #[cfg(feature = "pbr-dispersion")]
    kinds.push(("dispersive glass", panes_of(glass.with_dispersion(4.0))));
    #[cfg(feature = "pbr-strand")]
    {
        let strand = relic_core::StrandParams::velvet(0.0).with_primary_strength(0.2);
        kinds.push(("strand", tiles_of(red().with_strand(strand))));
    }
    kinds.push((
        "marschner hair",
        tiles_of(
            red().with_marschner_hair(
                relic_core::MarschnerHairParams::auburn()
                    .with_melanin(0.15)
                    .with_dye_color([0.95, 0.08, 0.05]),
            ),
        ),
    ));
    kinds.push((
        "cornea eye",
        tiles_of(
            red().with_eye(
                relic_core::EyeParams::amber()
                    .with_sclera_color([0.95, 0.08, 0.05])
                    .with_iris_color([0.95, 0.08, 0.05])
                    .with_iris_outer_color([0.85, 0.05, 0.04]),
            ),
        ),
    ));
    kinds.push((
        "skinned glass",
        Box::new(move |scene, at| {
            scene.add_mesh(tile(at - Vec3::Y * 0.3, unlit(white())));
            scene.add_skinned_mesh(slab_at(at, glass));
        }),
    ));
    let corners = [(-0.3, -0.3), (0.3, -0.3), (-0.3, 0.3), (0.3, 0.3)];
    let frame = move |x: f32| corners.map(|(u, v)| Vec3::new(u + x, 0.0, v)).to_vec();
    for (what, material) in [("VAT", red()), ("unlit VAT", unlit(red()))] {
        let add = move |scene: &mut Scene, at: Vec3| {
            let frames = [frame(at.x), frame(at.x)];
            let video = GeometryVideo::encode(2, 2, &frames, GeometryVideoConfig::new())
                .expect("encode the VAT test video");
            let mesh = VatMesh::new(Arc::new(video), material.with_double_sided(true));
            scene.add_vat_mesh(mesh.with_frustum_culled(false));
        };
        kinds.push((what, Box::new(add)));
    }
    kinds
}

/// `add` at both places.
fn both(add: &Add) -> Scene {
    let mut scene = lit_scene();
    add(&mut scene, GREY);
    add(&mut scene, COLOURED);
    scene
}

/// All [`kinds`], then red fog over some of them, and red shadows.
fn scenes() -> Vec<(&'static str, Scene)> {
    let mut scenes: Vec<_> = kinds()
        .iter()
        .map(|(what, add)| (*what, both(add)))
        .collect();
    let fog = Fog::from_linear(RED, 0.0, 7.0);
    for (what, add) in opaque_kinds() {
        // One kind for each shader that mixes the fog in itself.
        let what = match what {
            "lean untextured" => "fog over lean",
            "coated" => "fog over coated",
            "full" => "fog over full",
            "unlit" => "fog over unlit",
            "unlit cutout" => "fog over unlit cutout",
            "skinned" => "fog over skinned",
            "skinned full" => "fog over skinned full",
            "skinned unlit" => "fog over skinned unlit",
            "skinned unlit cutout" => "fog over skinned unlit cutout",
            "dual quaternion" => "fog over dual quaternion",
            "dual quaternion full" => "fog over dual quaternion full",
            "dual quaternion unlit" => "fog over dual quaternion unlit",
            _ => continue,
        };
        scenes.push((what, both(&add).with_fog(fog)));
    }

    let mut shadows = Scene::new().with_background(0x000000);
    shadows.add_directional_light(DirectionalLight::new(TO_LIGHT, 1.0).with_cast_shadow(true));
    let catcher = ShadowMaterial {
        color: RED,
        opacity: 1.0,
    };
    let ground = PlaneGeometry::new(2.0, 2.0);
    shadows.add_mesh(Mesh::shadow_catcher(ground, catcher));
    // Out of the picture, but between the ground and the light.
    let lid = Mesh::new(Geometry::Box(Vec3::new(2.4, 0.1, 2.4)), red());
    shadows.add_mesh(lid.with_position(TO_LIGHT * 2.6));
    scenes.push(("shadow catcher", shadows));
    scenes
}

const OUTPUTS: [Output; 3] = [Output::Display, Output::Direct, Output::Composer];

#[test]
fn every_kind_of_mesh_is_grey_outside_a_region_and_keeps_its_colour_inside() {
    let camera = camera();
    let scenes = scenes();
    for (f16, gpu) in &gpus() {
        for output in OUTPUTS {
            let mut without = Painter::new(gpu, output, 0.9, None);
            let mut with = Painter::new(gpu, output, 0.9, Some(REGION));
            for (what, scene) in &scenes {
                let what = format!("{what}, {output:?}, f16: {f16}");
                let plain = without.draw(scene, &camera);
                let before = plain.at(&camera, GREY);
                assert!(is_coloured(before), "{what}: {before:?} plain");
                let scene = scene.clone().with_color_hook_values(region());
                let hooked = with.draw(&scene, &camera);
                let grey = hooked.at(&camera, GREY);
                assert!(is_grey(grey), "{what}: {grey:?} outside");
                let [kept, was] = [&hooked, &plain].map(|f| f.at(&camera, COLOURED));
                let most = kept.iter().zip(was).map(|(a, b)| (a - b).abs()).max();
                assert!(most <= Some(1), "{what}: {kept:?} for {was:?} inside");
            }
        }
    }
}

#[test]
fn a_hook_that_changes_nothing_or_has_no_values_leaves_every_kind_of_mesh_alone() {
    let camera = camera();
    let scenes = scenes();
    for (f16, gpu) in &gpus() {
        for output in OUTPUTS {
            let mut without = Painter::new(gpu, output, 0.9, None);
            let mut identity = Painter::new(gpu, output, 0.9, Some(IDENTITY));
            let mut no_values = Painter::new(gpu, output, 0.9, Some(REGION));
            for (what, scene) in &scenes {
                let what = format!("{what}, {output:?}, f16: {f16}");
                let plain = without.draw(scene, &camera);
                let most = no_values.draw(scene, &camera).most_difference(&plain);
                assert!(most <= 1, "{what}: {most} without values");
                let scene = scene.clone().with_color_hook_values(ColorHookValues::EMPTY);
                let most = identity.draw(&scene, &camera).most_difference(&plain);
                assert!(most <= 1, "{what}: {most} with an identity");
            }
        }
    }
}

/// A renderer that has drawn a scene takes a hook, or gives it up, in all that it has compiled.
#[test]
fn a_hook_set_between_frames_reaches_both_skinning_modes() {
    let camera = camera();
    let hook = || Some(ColorHook::new(REGION).expect("a valid hook"));
    for (f16, gpu) in &gpus() {
        for (what, add) in [
            ("linear", slabs_of(red())),
            ("dual quaternion", dual_quaternion_slabs_of(red())),
        ] {
            let what = format!("{what}, f16: {f16}");
            let scene = both(&add).with_color_hook_values(region());
            let mut painter = Painter::new(gpu, Output::Display, 0.9, None);
            let plain = painter.draw(&scene, &camera);
            assert!(is_coloured(plain.at(&camera, GREY)), "{what}: plain");
            painter.renderer.set_color_hook(hook());
            let hooked = painter.draw(&scene, &camera).at(&camera, GREY);
            assert!(is_grey(hooked), "{what}: {hooked:?} with a hook");
            painter.renderer.set_color_hook(None);
            let most = painter.draw(&scene, &camera).most_difference(&plain);
            assert_eq!(most, 0, "{what}: without it again");
        }
    }
}

/// Half the light is half the exposure. Light that a hook reached twice, as the scene behind glass
/// easily is, would be a quarter, and light that it missed would be whole.
#[test]
fn a_hook_reaches_all_the_light_of_a_mesh_exactly_once() {
    let camera = camera();
    let scenes = scenes();
    for (f16, gpu) in &gpus() {
        let mut dimmed = Painter::new(gpu, Output::Composer, 0.4, None);
        let mut hooked = Painter::new(gpu, Output::Composer, 0.8, Some(HALF));
        for (what, scene) in &scenes {
            let want = dimmed.draw(scene, &camera);
            let before = want.at(&camera, GREY);
            assert!(is_coloured(before), "{what}, f16 {f16}: {before:?}");
            let scene = scene.clone().with_color_hook_values(ColorHookValues::EMPTY);
            let most = hooked.draw(&scene, &camera).most_difference(&want);
            assert!(most <= 1, "{what}, f16 {f16}: {most}");
        }
    }
}

/// Without the hook the edges of the bar behind the lens split into colours.
#[cfg(feature = "pbr-dispersion")]
#[test]
fn dispersive_glass_has_no_coloured_fringes_where_a_hook_leaves_grey() {
    use relic_core::{PerspectiveCamera, SphereGeometry};

    let camera = PerspectiveCamera::new(0.65, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO)
        .into_camera();
    let mut scene = lit_scene();
    let bar = Mesh::new(Geometry::Box(Vec3::new(0.45, 3.6, 0.1)), unlit(white()));
    scene.add_mesh(bar.with_position(Vec3::NEG_Z * 2.0));
    let glass = StandardMaterial::refractive_glass(0xffffff, 1.9, 0.04)
        .with_thickness(1.4)
        .with_dispersion(4.0);
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.1, 40), glass));
    let nowhere = ColorHookValues::new([[0.0, 0.0, 0.0, -1.0]]);
    let grey_scene = scene.clone().with_color_hook_values(nowhere);
    let most_colour = |frame: &Frame| {
        let pixels = frame.0.as_chunks::<4>().0.iter();
        let spread = |[r, g, b, _]: &[u8; 4]| r.max(g).max(b) - r.min(g).min(b);
        pixels.map(spread).max().unwrap_or(0)
    };
    for (f16, gpu) in &gpus() {
        for output in OUTPUTS {
            let mut painter = Painter::new(gpu, output, 0.9, Some(REGION));
            let plain = most_colour(&painter.draw(&scene, &camera));
            assert!(plain > 40, "{output:?}, f16 {f16}: {plain} plain");
            let grey = most_colour(&painter.draw(&grey_scene, &camera));
            assert!(grey <= 2, "{output:?}, f16 {f16}: {grey} grey");
        }
    }
}

/// In front of one colour the three taps of dispersive glass see the same, also when a hook that is
/// not linear recolours them one by one.
#[cfg(feature = "pbr-dispersion")]
#[test]
fn glass_with_and_without_dispersion_is_the_same_in_front_of_one_colour() {
    const CONTRAST: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
        return 0.18 * pow(max(rgb, vec3<f32>(0.0)) / 0.18, vec3<f32>(1.6));
    }";
    use relic_core::{PerspectiveCamera, SphereGeometry};

    let camera = PerspectiveCamera::new(0.65, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO)
        .into_camera();
    let scene = |dispersion: f32| {
        let mut scene = lit_scene().with_color_hook_values(ColorHookValues::EMPTY);
        let paint = unlit(StandardMaterial::new([0.5, 0.3, 0.2], 0.0, 1.0));
        let wall = Mesh::new(Geometry::Box(Vec3::new(60.0, 60.0, 0.1)), paint);
        scene.add_mesh(wall.with_position(Vec3::NEG_Z * 3.0));
        let glass = StandardMaterial::refractive_glass(0xffe0c0, 1.5, 0.04)
            .with_thickness(0.6)
            .with_dispersion(dispersion);
        scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 40), glass));
        scene
    };
    for (f16, gpu) in &gpus() {
        for output in OUTPUTS {
            for wgsl in [None, Some(CONTRAST)] {
                let mut painter = Painter::new(gpu, output, 0.9, wgsl);
                let [without, with] = [0.0, 4.0].map(|d| painter.draw(&scene(d), &camera));
                let off = with.most_difference(&without);
                let what = format!("{output:?}, f16 {f16}, hook {}", wgsl.is_some());
                assert!(off <= 1, "{what}: {off}");
            }
        }
    }
}

#[cfg(feature = "xr")]
mod multiview {
    use relic_core::glam::Quat;
    use relic_core::{XrPose, XrStereoViews};
    use relic_render::{StereoMultiviewAttachments, supports_multiview_samples, wgpu};

    use super::*;

    /// The two layers of `texture`, `W` by `H` RGBA pixels each.
    fn read_layers(gpu: &GpuContext, texture: &wgpu::Texture) -> [Frame; 2] {
        let bytes_per_row = W * 4;
        assert_eq!(bytes_per_row % 256, 0, "a row needs no padding");
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("color-hook-multiview-readback"),
            size: u64::from(bytes_per_row * H * 2),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(H),
                },
            },
            texture.size(),
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = slice.get_mapped_range().expect("range");
        let (left, right) = mapped.split_at((bytes_per_row * H) as usize);
        [Frame(left.to_vec()), Frame(right.to_vec())]
    }

    /// Both eyes are exposed and tone-mapped in the shaders, as for a headset.
    #[test]
    fn both_eyes_of_one_pass_are_grey_outside_a_region() {
        for shader_f16 in [false, true] {
            let options = GpuContextOptions::new()
                .with_multiview(true)
                .with_shader_f16(shader_f16);
            let Ok(gpu) = GpuContext::headless_with(options) else {
                return;
            };
            if !supports_multiview_samples(&gpu.device, 2) {
                eprintln!("skipping GPU test: no multisampled multiview");
                return;
            }
            check_both_eyes(&gpu, shader_f16);
        }
    }

    fn check_both_eyes(gpu: &GpuContext, f16: bool) {
        let formats = TargetFormats {
            samples: 2,
            ..TargetFormats::default()
        };
        let color = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color-hook-multiview"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = color.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(2),
            ..Default::default()
        });
        let attachments = StereoMultiviewAttachments::new(&gpu.device, W, H, formats);
        // Three metres above the floor, looking straight down with -Z at the top.
        let down = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let pose = XrPose::new(Vec3::new(0.0, 3.0, 0.0), down);
        let views = XrStereoViews::from_head_pose(pose, 0.8, 0.9, 1.0);
        let eyes = [views.left_camera(), views.right_camera()];

        let mut painters = [None, Some(IDENTITY), Some(REGION)].map(|hook| {
            let mut renderer = Renderer::new(&gpu.device, formats);
            renderer.set_direct_exposure(0.9);
            renderer.set_color_hook(hook.map(|wgsl| ColorHook::new(wgsl).expect("a valid hook")));
            renderer
        });
        let mut scenes: Vec<_> = opaque_kinds()
            .iter()
            .map(|(what, add)| (*what, both(add)))
            .collect();
        let fog = Fog::from_linear(RED, 0.0, 4.0);
        scenes.push(("fog", both(&tiles_of(red())).with_fog(fog)));
        for (what, scene) in scenes {
            let scene = scene.with_color_hook_values(region());
            let [plain, same, hooked] = painters.each_mut().map(|renderer| {
                assert!(
                    renderer.can_encode_stereo_multiview(&gpu.device, &scene),
                    "{what}"
                );
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.encode_stereo_multiview_into(
                    &gpu.device,
                    &gpu.queue,
                    &mut encoder,
                    &scene,
                    &views,
                    attachments.target(&view),
                );
                gpu.queue.submit([encoder.finish()]);
                read_layers(gpu, &color)
            });
            for (eye, camera) in eyes.iter().enumerate() {
                let what = format!("{what}, eye {eye}, f16: {f16}");
                let before = plain[eye].at(camera, GREY);
                assert!(is_coloured(before), "{what}: {before:?} plain");
                let most = same[eye].most_difference(&plain[eye]);
                assert!(most <= 1, "{what}: {most} with an identity");
                let grey = hooked[eye].at(camera, GREY);
                assert!(is_grey(grey), "{what}: {grey:?} outside");
                let [kept, was] = [&hooked, &plain].map(|f| f[eye].at(camera, COLOURED));
                let most = kept.iter().zip(was).map(|(a, b)| (a - b).abs()).max();
                assert!(most <= Some(1), "{what}: {kept:?} for {was:?} inside");
            }
        }
    }
}
