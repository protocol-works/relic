//! GPU tests for a whole colour hook of a project, a black-and-white [`Film`] with colour patches:
//! every kind of drawable is grey outside its patches and keeps its colour inside them, in the display-referred, direct-exposure, composer and
//! single-pass stereo outputs.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

mod film_support;

use std::sync::Arc;

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, Camera, Decal, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Fog, GaussianSplat, GaussianSplatCloud, Geometry, GeometryVideo,
    GeometryVideoConfig, LineSegments, Mesh, OrthographicCamera, PerspectiveCamera, PlaneGeometry,
    Points, PointsMaterial, Reflector, RibbonCurve, Scene, ShaderMaterial, Skeleton, SkinnedMesh,
    Sprite, StandardMaterial, Texture2D, VatMesh, Water, WaterSurface, box_mesh,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, SplatPass,
    SsaoConfig, SsrConfig, TargetFormats, ToneMapping, wgpu,
};

use film_support::{Film, FilmPatch, Filmed, film_hook};

const W: u32 = 128;
const H: u32 = 128;

/// Where the grey copy of an object stands, and the coloured one.
const GREY: Vec3 = Vec3::new(-0.5, 0.0, 0.0);
const COLOURED: Vec3 = Vec3::new(0.5, 0.0, 0.0);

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

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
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

fn lit_scene() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.6))
        .with_directional_light(DirectionalLight::new(Vec3::new(1.0, 1.0, 0.4), 1.0))
}

/// All grey but for a sphere around [`COLOURED`] that covers the object there.
fn film() -> Film {
    Film::new().with_patch(FilmPatch::new(COLOURED, 0.9).with_softness(0.4))
}

fn red() -> StandardMaterial {
    StandardMaterial::new([0.7, 0.03, 0.02], 0.0, 0.8).with_rim(0.0)
}

/// `material` shown in its own colour without any light.
fn unlit(material: StandardMaterial) -> StandardMaterial {
    StandardMaterial {
        emissive: -1.0,
        ..material
    }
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
}

/// A renderer that has the film, whether or not a scene uses it.
fn filmed_renderer(device: &wgpu::Device, formats: TargetFormats) -> Renderer {
    let mut renderer = Renderer::new(device, formats);
    renderer.set_color_hook(film_hook());
    renderer
}

fn render(gpu: &GpuContext, scene: &Scene, camera: &Camera, output: Output) -> Frame {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    if output == Output::Composer {
        return compose(gpu, scene, camera, bare_composer());
    }
    let mut renderer = filmed_renderer(&gpu.device, formats);
    if output == Output::Direct {
        renderer.set_direct_exposure(0.9);
    }
    renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    Frame(target.read_rgba(&gpu.device, &gpu.queue).expect("readback"))
}

fn bare_composer() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
}

fn compose(gpu: &GpuContext, scene: &Scene, camera: &Camera, config: PostProcessConfig) -> Frame {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let mut composer = EffectComposer::with_config(&gpu.device, W, H, formats.samples, config);
    let mut renderer = filmed_renderer(&gpu.device, composer.hdr_formats());
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        scene,
        camera,
        &target,
    );
    Frame(target.read_rgba(&gpu.device, &gpu.queue).expect("readback"))
}

/// The most any pixel of `frame` is off grey.
fn most_colour(frame: &Frame) -> u8 {
    let spread = |p: &[u8; 4]| {
        let [r, g, b, _] = *p;
        r.max(g).max(b) - r.min(g).min(b)
    };
    let pixels = frame.0.as_chunks::<4>().0;
    pixels.iter().map(spread).max().unwrap_or(0)
}

fn is_grey(p: [i32; 3]) -> bool {
    let (min, max) = (p.iter().min().unwrap_or(&0), p.iter().max().unwrap_or(&0));
    max - min <= 2 && *max > 8
}

fn is_coloured(p: [i32; 3]) -> bool {
    p[0] > p[1] + 40 && p[0] > p[2] + 40
}

/// Renders what `add` places at [`GREY`] and at [`COLOURED`] with and without a film, in every
/// output.
fn check(gpu: &GpuContext, what: &str, add: &dyn Fn(&mut Scene, Vec3)) {
    let camera = camera();
    let mut scene = lit_scene();
    add(&mut scene, GREY);
    add(&mut scene, COLOURED);
    for output in [Output::Display, Output::Direct, Output::Composer] {
        scene.set_film(None);
        let plain = render(gpu, &scene, &camera, output);
        scene.set_film(Some(film()));
        let filmed = render(gpu, &scene, &camera, output);

        let before = plain.at(&camera, GREY);
        assert!(is_coloured(before), "{what}, {output:?}: {before:?} plain");
        let grey = filmed.at(&camera, GREY);
        assert!(is_grey(grey), "{what}, {output:?}: {grey:?} outside");
        assert_eq!(
            filmed.at(&camera, COLOURED),
            plain.at(&camera, COLOURED),
            "{what}, {output:?}: the middle of a patch keeps its colour"
        );
    }
}

/// A tile of `material` over `at`.
fn tile(at: Vec3, material: StandardMaterial) -> Mesh {
    Mesh::new(PlaneGeometry::new(0.6, 0.6), material).with_position(at)
}

fn red_texture() -> Texture2D {
    Texture2D::from_rgba8(1, 1, vec![220, 20, 16, 255])
}

#[test]
fn meshes_of_every_shading_profile_are_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    let mut glass = red();
    glass.transmission = 0.6;
    let kinds: [(&str, StandardMaterial); 7] = [
        ("lean untextured", red()),
        ("coated", red().with_clearcoat(0.6, 0.3)),
        ("full", red().with_iridescence(0.05, 1.3)),
        ("translucent", red().with_translucency(0.5, 0xffffff)),
        ("unlit", unlit(red())),
        ("blended", red().with_opacity(0.8)),
        ("glass", glass),
    ];
    for (what, material) in kinds {
        check(&gpu, what, &|scene, at| {
            scene.add_mesh(tile(at, material));
        });
    }
    let white = StandardMaterial::new([1.0; 3], 0.0, 0.8).with_rim(0.0);
    for (what, material) in [("lean textured", white), ("unlit textured", unlit(white))] {
        check(&gpu, what, &|scene, at| {
            let map = scene.add_texture(red_texture());
            scene.add_mesh(tile(at, material.with_map(map)));
        });
    }
}

#[test]
fn skinned_meshes_are_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    for (what, material) in [
        ("skinned", red()),
        ("skinned full", red().with_clearcoat(0.6, 0.3)),
        ("skinned unlit", unlit(red())),
    ] {
        check(&gpu, what, &|scene, at| {
            // No joints: the palette is the identity, so the vertices place the slab.
            let mut slab = box_mesh(Vec3::new(0.6, 0.1, 0.6));
            for vertex in &mut slab.vertices {
                vertex.pos[0] += at.x;
            }
            let count = slab.vertices.len();
            scene.add_skinned_mesh(
                SkinnedMesh::new(
                    slab,
                    vec![[0; 4]; count],
                    vec![[1.0, 0.0, 0.0, 0.0]; count],
                    Skeleton::new(Vec::new(), Vec::new()),
                    material,
                )
                .with_frustum_culled(false),
            );
        });
    }
}

#[test]
fn points_and_sprites_are_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    check(&gpu, "points", &|scene, at| {
        let material = PointsMaterial::new([0.7, 0.03, 0.02], 0.4);
        scene.add_points(Points::new(vec![at], material));
    });
    check(&gpu, "sprite", &|scene, at| {
        scene.add_sprite(Sprite::new(Vec2::splat(0.4), [0.7, 0.03, 0.02, 1.0]).with_position(at));
    });
}

#[test]
fn lines_ribbons_decals_and_vat_meshes_are_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    check(&gpu, "lines", &|scene, at| {
        // Close enough together to cover the pixel over `at`.
        let segments: Vec<[Vec3; 2]> = (-6..=6)
            .map(|k| Vec3::new(at.x + k as f32 / 128.0, 0.0, 0.0))
            .map(|p| [p - Vec3::Z * 0.2, p + Vec3::Z * 0.2])
            .collect();
        scene.add_lines(LineSegments::new(&segments, [0.7, 0.03, 0.02, 1.0]));
    });
    #[cfg(feature = "wide-lines")]
    check(&gpu, "wide line", &|scene, at| {
        let segment = [at - Vec3::Z * 0.2, at + Vec3::Z * 0.2];
        scene.add_lines(LineSegments::new(&[segment], [0.7, 0.03, 0.02, 1.0]).with_width_px(12.0));
    });
    check(&gpu, "ribbon", &|scene, at| {
        let z = Vec3::Z * 0.3;
        scene.add_ribbon(RibbonCurve::bezier(
            at - z,
            at,
            at + z,
            0.3,
            [0.5, 0.02, 0.02],
            1.0,
            8,
        ));
    });
    check(&gpu, "decal", &|scene, at| {
        let map = scene.add_texture(red_texture());
        scene.add_mesh(tile(at, StandardMaterial::new([0.5; 3], 0.0, 0.9)));
        scene.add_decal(
            Decal::new(map)
                .with_xyz(at.x, 0.0, at.z)
                .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
                .with_size(0.5, 0.5, 0.5),
        );
    });

    check(&gpu, "weathering decal", &|scene, at| {
        let map = scene.add_texture(red_texture());
        scene.add_mesh(tile(at, StandardMaterial::new([0.5; 3], 0.0, 0.9)));
        scene.add_decal(
            Decal::weathering(map)
                .with_stain_opacity(0.9)
                .with_xyz(at.x, 0.0, at.z)
                .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
                .with_size(0.5, 0.5, 0.5),
        );
    });

    let corners = [(-0.3, -0.3), (0.3, -0.3), (-0.3, 0.3), (0.3, 0.3)];
    let frame = |x: f32| corners.map(|(u, v)| Vec3::new(u + x, 0.0, v)).to_vec();
    check(&gpu, "VAT", &|scene, at| {
        let frames = [frame(at.x), frame(at.x)];
        let video = GeometryVideo::encode(2, 2, &frames, GeometryVideoConfig::new())
            .expect("encode the VAT test video");
        let mesh = VatMesh::new(Arc::new(video), red().with_double_sided(true));
        scene.add_vat_mesh(mesh.with_frustum_culled(false));
    });
}

#[test]
fn a_mirror_shows_the_filmed_scene_and_its_own_tint_is_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    // A red mirror under white tiles behind the camera, then a clear one under red tiles. The
    // tiles hang close enough for the patch over the mirror to hold them too.
    for (what, tint, above) in [
        ("tinted mirror", [0.7, 0.03, 0.02], [1.0; 3]),
        ("mirror image", [1.0; 3], [0.7, 0.03, 0.02]),
    ] {
        let camera = OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        let mut scene = lit_scene();
        for at in [GREY, COLOURED] {
            let shown = unlit(StandardMaterial::new(above, 0.0, 1.0));
            scene.add_mesh(
                tile(at + Vec3::Y * 0.3, shown)
                    .with_rotation(Quat::from_rotation_x(std::f32::consts::PI)),
            );
            let mut mirror = Reflector::new(0.6, 0.6).with_position(at);
            mirror.reflectivity = 1.0;
            mirror.color = tint;
            scene.add_reflector(mirror);
        }
        for output in [Output::Display, Output::Direct, Output::Composer] {
            scene.set_film(None);
            let plain = render(&gpu, &scene, &camera, output);
            scene.set_film(Some(film()));
            let filmed = render(&gpu, &scene, &camera, output);
            let before = plain.at(&camera, GREY);
            assert!(is_coloured(before), "{what}, {output:?}: {before:?} plain");
            let grey = filmed.at(&camera, GREY);
            assert!(is_grey(grey), "{what}, {output:?}: {grey:?} outside");
            assert_eq!(
                filmed.at(&camera, COLOURED),
                plain.at(&camera, COLOURED),
                "{what}, {output:?}: inside"
            );
        }
    }
}

#[test]
fn a_kept_reflection_is_drawn_again_when_the_film_changes() {
    let Some(gpu) = gpu() else { return };
    let mut scene = lit_scene();
    scene.add_mesh(tile(Vec3::new(0.0, 1.0, 0.0), red()).with_rotation(Quat::from_rotation_x(1.0)));
    scene.add_reflector(Reflector::new(4.0, 4.0).with_cache_motion_threshold(0.05, 0.01));
    let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO)
        .into_camera();
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let mut renderer = filmed_renderer(&gpu.device, formats);
    let mut cached = |scene: &Scene| {
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
        renderer.stats().cached_reflections
    };
    cached(&scene);
    assert_eq!(cached(&scene), 1, "nothing changed");
    scene.set_film(Some(film()));
    assert_eq!(cached(&scene), 0, "film switched on");
    assert_eq!(cached(&scene), 1, "nothing changed under the film");
    scene.set_film(Some(film().with_patch(FilmPatch::new(GREY, 0.5))));
    assert_eq!(cached(&scene), 0, "a second patch");
}

/// Submits `encoder` after an empty scene with `film`, and in its scene pass what `record` draws
/// itself with the hook of `renderer`.
fn draw_in(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    mut encoder: wgpu::CommandEncoder,
    film: Option<Film>,
    camera: &Camera,
    record: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Frame {
    let mut empty = Scene::new().with_background(0x000000);
    empty.set_film(film);
    let target = OffscreenTarget::new(&gpu.device, W, H, renderer.formats());
    renderer.encode_into_with_custom_draws(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &empty,
        camera,
        &target,
        |_, pass| record(pass),
    );
    gpu.queue.submit([encoder.finish()]);
    Frame(target.read_rgba(&gpu.device, &gpu.queue).expect("readback"))
}

/// Splats are drawn by the caller, who hands them the hook.
#[test]
fn splats_are_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();
    let camera = camera();
    let splat = |at: Vec3| {
        GaussianSplat::new(at, Vec3::splat(0.12), Quat::IDENTITY)
            .with_color([0.7, 0.03, 0.02])
            .with_opacity(1.0)
    };
    // In model space, a metre away from where the transform puts them.
    let shift = Vec3::Z * 1.0;
    let cloud = GaussianSplatCloud::from_splats(vec![splat(GREY - shift), splat(COLOURED - shift)]);
    let mut pass = SplatPass::new(&gpu.device, formats);
    let mut renderer = filmed_renderer(&gpu.device, formats);
    pass.set_color_hook(&gpu.device, renderer.color_hook_binding());
    let mut mesh = pass
        .upload(&gpu.device, &gpu.queue, &cloud)
        .expect("upload splats")
        .with_transform(relic_core::glam::Mat4::from_translation(shift));
    let mut draw = |film: Option<Film>| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pass.prepare(
            &gpu.queue,
            &mut encoder,
            &mut mesh,
            &camera,
            [W as f32, H as f32],
        );
        draw_in(&gpu, &mut renderer, encoder, film, &camera, |render| {
            pass.draw(render, &mesh);
        })
    };
    let (plain, filmed) = (draw(None), draw(Some(film())));
    assert!(is_coloured(plain.at(&camera, GREY)));
    assert!(is_grey(filmed.at(&camera, GREY)));
    assert_eq!(filmed.at(&camera, COLOURED), plain.at(&camera, COLOURED));
}

/// Everything with a pass of its own that covers the ground or the sky, under a film without
/// patches: no pixel keeps any colour.
#[test]
fn a_film_without_patches_leaves_no_colour_in_terrain_grass_and_skies() {
    let Some(gpu) = gpu() else { return };
    let high = PerspectiveCamera::new(0.9, 1.0, 0.1, 2000.0)
        .look_at(Vec3::new(0.0, 60.0, 90.0), Vec3::new(0.0, 45.0, 0.0))
        .into_camera();
    let low = PerspectiveCamera::new(0.8, 1.0, 0.1, 100.0)
        .look_at(Vec3::new(0.0, 2.2, 5.5), Vec3::new(0.0, 0.3, 0.0))
        .into_camera();
    let mut mirror = lit_scene().with_background(0x2050c0);
    mirror.add_reflector(Reflector::new(4.0, 4.0));
    let mut atmosphere = lit_scene();
    atmosphere.set_atmosphere(Some(AtmosphereConfig::golden_hour()));
    let sky = EnvironmentMap::sunset_sky(32, 16, Vec3::new(-0.4, 0.75, 0.5));
    let skybox = lit_scene().with_environment(EnvironmentConfig::new(sky));
    let mut scenes = vec![
        ("mirror under a plain background", &low, mirror),
        ("atmosphere", &high, atmosphere),
        ("skybox", &high, skybox),
    ];
    #[cfg(feature = "grass-blades")]
    scenes.push((
        "grass",
        &low,
        lit_scene().with_grass(
            relic_core::GrassFieldConfig::new()
                .with_area_size([16.0, 16.0])
                .with_blade_count(20_000)
                .with_blade_height(0.65),
        ),
    ));
    #[cfg(feature = "terrain-clipmaps")]
    scenes.push((
        "terrain",
        &high,
        lit_scene().with_terrain(
            relic_core::TerrainConfig::new(Arc::new(relic_core::HeightField::procedural(64, 7)))
                .with_world_size(800.0)
                .with_max_height(40.0),
        ),
    ));
    for (what, camera, scene) in &mut scenes {
        for output in [Output::Display, Output::Direct, Output::Composer] {
            scene.set_film(None);
            let plain = most_colour(&render(&gpu, scene, camera, output));
            assert!(plain > 20, "{what}, {output:?}: {plain} plain");
            scene.set_film(Some(Film::new()));
            let filmed = most_colour(&render(&gpu, scene, camera, output));
            assert!(filmed <= 2, "{what}, {output:?}: {filmed:?} filmed");
        }
    }
}

/// A red metal floor in front of a blue wall: its screen-space reflections carry the floor's
/// tint, which no forward pass has graded.
#[test]
fn a_film_without_patches_leaves_no_colour_in_screen_space_reflections() {
    let Some(gpu) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.8, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 1.6, 5.0), Vec3::new(0.0, 0.3, 0.0))
        .into_camera();
    let mut scene = lit_scene();
    let floor = StandardMaterial::new([0.8, 0.1, 0.05], 1.0, 0.08);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), floor));
    let wall = StandardMaterial::emissive_hex(0xc0d0ff, 1.8);
    scene.add_mesh(tile(Vec3::new(0.0, 0.8, -1.2), wall).with_rotation(Quat::from_rotation_x(1.5)));
    let reflections = bare_composer().with_ssr(SsrConfig::new());
    let plain = compose(&gpu, &scene, &camera, reflections);
    let without = compose(&gpu, &scene, &camera, bare_composer());
    assert!(plain.0 != without.0, "the floor reflects the wall");
    scene.set_film(Some(Film::new()));
    let filmed = most_colour(&compose(&gpu, &scene, &camera, reflections));
    assert!(filmed <= 2, "{filmed} filmed");
}

#[cfg(feature = "volumetric-clouds")]
#[test]
fn a_film_without_patches_leaves_no_colour_in_volumetric_clouds() {
    let Some(gpu) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 2000.0)
        .look_at(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 6.0, -8.0))
        .into_camera();
    let mut scene = lit_scene();
    let clear = compose(&gpu, &scene, &camera, bare_composer());
    scene.set_atmosphere(Some(AtmosphereConfig::golden_hour()));
    scene.volumetric_clouds = Some(relic_core::VolumetricCloudConfig::new());
    let plain = compose(&gpu, &scene, &camera, bare_composer());
    assert!(plain.0 != clear.0, "clouds are drawn");
    assert!(most_colour(&plain) > 20, "golden hour has a colour");
    scene.set_film(Some(Film::new()));
    let filmed = most_colour(&compose(&gpu, &scene, &camera, bare_composer()));
    assert!(filmed <= 2, "{filmed} filmed");
}

/// Linear radiance as the frame holds it, clamped to `1.0`, without a display curve.
fn linear_composer() -> PostProcessConfig {
    bare_composer().with_tone_mapping(ToneMapping::None)
}

/// The linear colour of an 8-bit sRGB pixel.
fn linear(p: [i32; 3]) -> [f32; 3] {
    p.map(|c| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

/// The stain and the shine of a weathering decal over black ground: half the opacity is half
/// the light, whatever the contrast of the film.
#[test]
fn the_contrast_of_a_film_leaves_the_coverage_of_a_weathering_decal_alone() {
    let Some(gpu) = gpu() else { return };
    let camera = camera();
    let black = unlit(StandardMaterial::new([0.0; 3], 0.0, 1.0));
    for (what, stain_opacity, wetness) in [("stain", 0.8, 0.0), ("shine", 0.0, 1.0)] {
        let shown = |opacity: f32, film: Option<Film>| {
            let mut scene = lit_scene().with_directional_light(DirectionalLight::new(Vec3::Y, 1.0));
            scene.set_film(film);
            let map = scene.add_texture(red_texture());
            scene.add_mesh(tile(Vec3::ZERO, black));
            scene.add_decal(
                Decal::weathering(map)
                    .with_stain_opacity(stain_opacity)
                    .with_wetness(wetness)
                    .with_roughness(0.3)
                    .with_opacity(opacity)
                    .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
                    .with_size(0.5, 0.5, 0.5),
            );
            let frame = compose(&gpu, &scene, &camera, linear_composer());
            linear(frame.at(&camera, Vec3::ZERO))[0]
        };
        for film in [None, Some(Film::new().with_contrast(1.4))] {
            let (full, half) = (shown(1.0, film), shown(0.5, film));
            let contrast = film.map_or(1.0, |film| film.contrast);
            assert!(
                full > 0.1 && full < 0.95,
                "{what}, contrast {contrast}: {full}"
            );
            assert!(
                (half / full - 0.5).abs() < 0.02,
                "{what}, contrast {contrast}: {half} of {full}"
            );
        }
    }
}

/// Bent normals steer the light of a coloured environment in the finished picture, which the
/// film has already graded.
#[test]
fn a_film_without_patches_leaves_no_colour_in_bent_normal_occlusion() {
    let Some(gpu) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.75, 1.0, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.9, 4.4), Vec3::new(0.0, 0.3, -0.9))
        .into_camera();
    // A pale alcove, so that some of it is brighter than the light the environment can explain.
    let mut alcove = Scene::new()
        .with_background(0x000000)
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.8, 0.6), 1.5));
    let pale = StandardMaterial::new([0.8; 3], 0.0, 0.3);
    for (size, at) in [
        (Vec3::new(12.0, 0.4, 12.0), Vec3::new(0.0, -0.2, 1.0)),
        (Vec3::new(8.0, 2.6, 0.5), Vec3::new(0.0, 1.1, -1.25)),
        (Vec3::new(0.6, 0.8, 0.6), Vec3::new(0.4, 0.4, -0.7)),
    ] {
        alcove.add_mesh(Mesh::new(Geometry::Box(size), pale).with_position(at));
    }
    let sky = EnvironmentMap::sunset_sky(64, 32, Vec3::new(0.0, 0.85, -0.52).normalize());
    let lit_by_sky = alcove
        .clone()
        .with_environment(EnvironmentConfig::new(sky).with_intensity(1.5));
    let lit_by_ambient = alcove.with_ambient_light(AmbientLight::new(0xff7030, 0.9));
    let occlusion = SsaoConfig::default()
        .with_radius(1.1)
        .with_bent_normals(true)
        // Its tint follows the brightness of the pixel, not the environment.
        .with_multi_bounce(false);
    for (what, mut scene) in [("sky", lit_by_sky), ("ambient light", lit_by_ambient)] {
        for half_res in [false, true] {
            let config = linear_composer().with_ssao(occlusion.with_half_res(half_res));
            let plain = compose(&gpu, &scene, &camera, config);
            assert!(most_colour(&plain) > 20, "{what} has a colour");

            scene.set_film(Some(Film::new()));
            let filmed = compose(&gpu, &scene, &camera, config);
            let without = compose(&gpu, &scene, &camera, linear_composer());
            assert!(filmed.0 != without.0, "{what}: something is occluded");
            let colour = most_colour(&filmed);
            assert!(colour <= 2, "{what}, half {half_res}: {colour} filmed");

            // The middle of a patch keeps the colours of the steered light too.
            let corner = Vec3::new(-0.5, 0.05, -0.95);
            let patch = FilmPatch::new(corner, 2.0);
            scene.set_film(Some(Film::new().with_patch(patch)));
            let patched = compose(&gpu, &scene, &camera, config);
            assert_eq!(patched.at(&camera, corner), plain.at(&camera, corner));
            scene.set_film(None);
        }
    }
}

/// The three taps of dispersive glass split a white edge into colours, which grey film does not
/// have; a red bar in a patch is still red behind the glass.
#[cfg(feature = "pbr-dispersion")]
#[test]
fn dispersive_glass_has_no_coloured_fringes_on_grey_film() {
    use relic_core::SphereGeometry;
    use relic_render::GpuContextOptions;

    let camera = PerspectiveCamera::new(0.65, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO)
        .into_camera();
    let behind = Vec3::new(0.0, 0.0, -2.0);
    let scene_with = |bar: [f32; 3], film: Option<Film>| {
        let mut scene = lit_scene();
        scene.set_film(film);
        let bar = unlit(StandardMaterial::new(bar, 0.0, 1.0));
        scene.add_mesh(
            Mesh::new(Geometry::Box(Vec3::new(0.45, 3.6, 0.1)), bar).with_position(behind),
        );
        let glass = StandardMaterial::refractive_glass(0xffffff, 1.9, 0.04)
            .with_thickness(1.4)
            .with_dispersion(4.0);
        scene.add_mesh(Mesh::new(SphereGeometry::new(1.1, 40), glass));
        scene
    };
    for shader_f16 in [false, true] {
        let options = GpuContextOptions::new().with_shader_f16(shader_f16);
        let Ok(gpu) = GpuContext::headless_with(options) else {
            return;
        };
        for output in [Output::Display, Output::Direct, Output::Composer] {
            let what = format!("f16 {shader_f16}, {output:?}");
            let colour = |film| {
                let scene = scene_with([1.0; 3], film);
                most_colour(&render(&gpu, &scene, &camera, output))
            };
            let plain = colour(None);
            assert!(plain > 40, "{what}: {plain} plain");
            let filmed = colour(Some(Film::new()));
            assert!(filmed <= 2, "{what}: {filmed} filmed");
            let half = colour(Some(Film::new().with_grey(0.5)));
            assert!(half > 10 && half < plain, "{what}: {half} of {plain}");

            let patch = Film::new().with_patch(FilmPatch::new(behind, 0.8));
            let scene = scene_with([0.7, 0.03, 0.02], Some(patch));
            let seen = render(&gpu, &scene, &camera, output).at(&camera, Vec3::ZERO);
            assert!(is_coloured(seen), "{what}: {seen:?} in a patch");
        }
    }
}

/// The light that the air scatters in front of far ridges.
#[cfg(feature = "aerial-perspective")]
mod aerial {
    use relic_core::AerialPerspectiveConfig;

    use super::*;

    /// Two unlit walls half a kilometre away, black on the left and white on the right, as far
    /// from the azimuth of the sun, in air of `density`.
    fn walls(density: f32) -> (Scene, Camera, [Vec3; 2]) {
        let air = AerialPerspectiveConfig::new()
            .with_max_distance(1000.0)
            .with_density_scale(density);
        let mut scene = lit_scene()
            .with_atmosphere(AtmosphereConfig::golden_hour().with_aerial_perspective(air))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.3, -1.0), 1.0));
        let at = [-60.0, 60.0].map(|x| Vec3::new(x, 0.0, -500.0));
        for (at, albedo) in at.into_iter().zip([0.0, 1.0]) {
            let wall = unlit(StandardMaterial::new([albedo; 3], 0.0, 1.0));
            scene.add_mesh(
                Mesh::new(Geometry::Box(Vec3::new(100.0, 120.0, 1.0)), wall).with_position(at),
            );
        }
        let camera = PerspectiveCamera::new(0.6, 1.0, 0.1, 2000.0)
            .look_at(Vec3::ZERO, Vec3::NEG_Z)
            .into_camera();
        (scene, camera, at)
    }

    #[test]
    fn a_film_without_patches_leaves_no_colour_in_the_air() {
        let Some(gpu) = gpu() else { return };
        let (mut scene, camera, [black, _]) = walls(20.0);
        let plain = compose(&gpu, &scene, &camera, bare_composer());
        let veil = plain.at(&camera, black);
        assert!(!is_grey(veil), "the air has a colour: {veil:?}");
        scene.set_film(Some(Film::new()));
        let filmed = most_colour(&compose(&gpu, &scene, &camera, bare_composer()));
        assert!(filmed <= 2, "{filmed} filmed");

        // The sky behind stands in no patch, so a ridge that the air hides cannot either.
        let (mut hidden, ..) = walls(2000.0);
        hidden.set_film(Some(Film::new().with_patch(FilmPatch::new(black, 200.0))));
        let ridge = compose(&gpu, &hidden, &camera, bare_composer()).at(&camera, black);
        assert!(is_grey(ridge), "{ridge:?} in a patch");
    }

    /// The veil is the colour of deep air, graded as the sky is, by as much as there is of it.
    #[test]
    fn the_contrast_of_a_film_grades_the_air_as_the_sky() {
        let Some(gpu) = gpu() else { return };
        let exposure = 0.25;
        let config = linear_composer().with_exposure(exposure);
        let (mut scene, camera, [black, white]) = walls(5.0);
        let plain = compose(&gpu, &scene, &camera, config);
        let radiance = |frame: &Frame, at| linear(frame.at(&camera, at)).map(|c| c / exposure);
        let veil = radiance(&plain, black);
        // What the white wall is brighter by is what the air lets through.
        let cover = 1.0 - (radiance(&plain, white)[1] - veil[1]);
        assert!((0.2..0.8).contains(&cover), "{cover} of the wall is hidden");

        let film = Film::new().with_contrast(1.6);
        scene.set_film(Some(film));
        let filmed = radiance(&compose(&gpu, &scene, &camera, config), black);
        let want = film.grade_sky(veil.map(|c| c / cover)).map(|c| c * cover);
        for (got, want) in filmed.into_iter().zip(want) {
            assert!((got / want - 1.0).abs() < 0.08, "{got} for {want}");
        }
    }
}

/// Particles and cloth are drawn by the caller, who hands them the hook.
#[cfg(feature = "compute")]
#[test]
fn a_film_without_patches_leaves_no_colour_in_gpu_particles_and_cloth() {
    use relic_render::GpuSpringCloth;
    use relic_render::{ClothParams, ClothPins, GpuParticleParams, GpuParticleSystem};

    let Ok(gpu) = GpuContext::headless_compute() else {
        eprintln!("skipping GPU test: no compute-capable adapter");
        return;
    };
    let formats = TargetFormats::default();
    let mut renderer = filmed_renderer(&gpu.device, formats);
    let binding = renderer.color_hook_binding().cloned();
    let mut draw = |film, camera: &Camera, record: &dyn Fn(&mut wgpu::RenderPass<'_>)| {
        let encoder = gpu.device.create_command_encoder(&Default::default());
        draw_in(&gpu, &mut renderer, encoder, film, camera, record)
    };

    let params = GpuParticleParams::new()
        .with_emitter(Vec3::new(0.0, 0.5, 0.0), 0.7)
        .with_point_size(0.04);
    if let Some(mut particles) = GpuParticleSystem::try_new(&gpu.device, formats, 4096, params) {
        particles.set_color_hook(&gpu.device, binding.as_ref());
        let look = camera();
        let plain = draw(None, &look, &|pass| particles.draw(&gpu.queue, pass, &look));
        assert!(most_colour(&plain) > 20, "particles have their own colours");
        let filmed = draw(Some(Film::new()), &look, &|pass| {
            particles.draw(&gpu.queue, pass, &look);
        });
        assert!(filmed.0.iter().any(|&v| v > 8 && v < 255), "particles show");
        assert!(most_colour(&filmed) <= 2, "particles");
    }

    let front = PerspectiveCamera::new(0.9, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO)
        .into_camera();
    let cloth = GpuSpringCloth::try_new(
        &gpu.device,
        formats,
        8,
        8,
        Vec2::splat(1.5),
        ClothPins::default(),
        ClothParams::default(),
    );
    if let Some(mut cloth) = cloth {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        cloth.step(&gpu.queue, &mut encoder, 1.0 / 60.0, 0.0);
        gpu.queue.submit([encoder.finish()]);
        cloth.set_color_hook(&gpu.device, binding.as_ref());
        let plain = draw(None, &front, &|pass| cloth.draw(&gpu.queue, pass, &front));
        assert!(most_colour(&plain) > 20, "the cloth has a colour");
        let filmed = draw(Some(Film::new()), &front, &|pass| {
            cloth.draw(&gpu.queue, pass, &front);
        });
        assert!(
            filmed.0.iter().any(|&v| v > 8 && v < 255),
            "the cloth shows"
        );
        assert!(most_colour(&filmed) <= 2, "cloth");
    }
}

/// [`Film::grade`] and [`Film::colour_at`] against the shaders, along a row across two
/// overlapping patches.
#[test]
fn the_shaders_grade_as_the_cpu_does() {
    let Some(gpu) = gpu() else { return };
    let camera = camera();
    let colour = [0.7, 0.03, 0.02];
    let mut scene = lit_scene();
    scene.add_mesh(Mesh::from_shader(
        PlaneGeometry::new(2.4, 2.4),
        ShaderMaterial::from_fragment(FRAGMENT_WGSL),
    ));
    let film = Film::new()
        .with_grey(0.9)
        .with_tint([1.1, 1.0, 0.8])
        .with_contrast(1.4)
        .with_patch(FilmPatch::new(Vec3::new(-0.4, 0.0, 0.0), 0.5).with_softness(1.0))
        .with_patch(
            FilmPatch::new(Vec3::new(0.3, 0.1, 0.0), 0.6)
                .with_softness(0.3)
                .with_strength(0.6),
        )
        // Two that stay grey: all of it inside the first patch, part of it inside the second.
        .with_patch(FilmPatch::drain(Vec3::new(-0.45, 0.0, 0.0), 0.15).with_softness(0.4))
        .with_patch(FilmPatch::new(Vec3::new(0.35, 0.0, 0.0), 0.2).with_strength(-0.5));
    scene.set_film(Some(film));
    let frame = render(&gpu, &scene, &camera, Output::Display);
    for x in 0..W {
        // The middle of the pixel, on the row just below the centre.
        let p = Vec3::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 0.0, 1.0 / H as f32);
        let want = film.grade(colour, p).map(|linear| {
            let encoded = if linear <= 0.003_130_8 {
                linear * 12.92
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            encoded * 255.0
        });
        let i = ((H / 2 * W + x) * 4) as usize;
        for (c, want) in want.into_iter().enumerate() {
            let got = f32::from(frame.0[i + c]);
            assert!(
                (got - want).abs() <= 1.5,
                "at {p}: channel {c}, {got} for {want}"
            );
        }
    }
}

/// Only names the prelude does not have, so the world position has to be rebuilt.
const FULL_WGSL: &str = r#"
struct RelicScene {
    view_proj: mat4x4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>,
    camera_pos: vec4<f32>, fog_color: vec4<f32>, fog_params: vec4<f32>, time: vec4<f32>,
};
struct RelicModel { world: mat4x4<f32>, normal_mat: mat4x4<f32>, custom: array<vec4<f32>, 16> };
@group(0) @binding(0) var<uniform> scene: RelicScene;
@group(1) @binding(0) var<uniform> model: RelicModel;
struct Painted {
    @location(0) color: vec4<f32>,
};
@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return scene.view_proj * model.world * vec4<f32>(pos, 1.0);
}
@fragment
fn fs_main(@builtin(front_facing) front: bool) -> Painted {
    var out: Painted;
    out.color = vec4<f32>(0.7, 0.03, select(0.7, 0.02, front), 1.0);
    return out;
}
"#;

const FRAGMENT_WGSL: &str = r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.7, 0.03, 0.02, 1.0);
}
"#;

fn shader_tile(at: Vec3, material: ShaderMaterial) -> Mesh {
    Mesh::from_shader(PlaneGeometry::new(0.6, 0.6), material).with_position(at)
}

#[test]
fn custom_shaders_are_grey_outside_a_patch_without_knowing_about_it() {
    let Some(gpu) = gpu() else { return };
    check(&gpu, "fragment shader", &|scene, at| {
        scene.add_mesh(shader_tile(
            at,
            ShaderMaterial::from_fragment(FRAGMENT_WGSL),
        ));
    });
    check(&gpu, "full shader", &|scene, at| {
        scene.add_mesh(shader_tile(at, ShaderMaterial::new(FULL_WGSL)));
    });
}

#[test]
fn water_the_sky_and_fog_are_grey_outside_a_patch() {
    let Some(gpu) = gpu() else { return };
    check(&gpu, "water", &|scene, at| {
        let mut surface = WaterSurface::lake();
        surface.deep_color = [0.8, 0.02, 0.02];
        surface.shallow_color = [0.8, 0.02, 0.02];
        scene.add_water(Water::new(0.6, 0.6).with_surface(surface).with_position(at));
    });

    let camera = camera();
    let mut scene = lit_scene().with_background(0xc02010);
    scene.set_film(Some(film()));
    for output in [Output::Display, Output::Direct, Output::Composer] {
        let sky = render(&gpu, &scene, &camera, output).at(&camera, COLOURED);
        assert!(is_grey(sky), "background, {output:?}: {sky:?}");
    }

    // Fog that has fully set in over the ground: grey on the left, its own colour on the right.
    let mut scene = lit_scene().with_fog(Fog::from_linear([0.7, 0.03, 0.02], 0.0, 1.0));
    scene.add_mesh(tile(GREY, red()));
    scene.add_mesh(tile(COLOURED, red()));
    scene.set_film(Some(film()));
    for output in [Output::Display, Output::Direct, Output::Composer] {
        let frame = render(&gpu, &scene, &camera, output);
        let grey = frame.at(&camera, GREY);
        assert!(is_grey(grey), "fog, {output:?}: {grey:?}");
        assert!(is_coloured(frame.at(&camera, COLOURED)), "fog, {output:?}");
    }
}

#[cfg(feature = "xr")]
mod multiview {
    use relic_core::{XrPose, XrStereoViews};
    use relic_render::{GpuContextOptions, StereoMultiviewAttachments, supports_multiview_samples};

    use super::*;

    /// The two layers of `texture`, `W` by `H` RGBA pixels each.
    fn read_layers(gpu: &GpuContext, texture: &wgpu::Texture) -> [Frame; 2] {
        let bytes_per_row = W * 4;
        assert_eq!(bytes_per_row % 256, 0, "a row needs no padding");
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("film-multiview-readback"),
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
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 2,
            },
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

    /// A headset's frame: both eyes in one pass, exposed and tone-mapped in the shaders.
    #[test]
    fn both_eyes_of_a_direct_multiview_frame_are_grey_outside_a_patch() {
        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if !supports_multiview_samples(&gpu.device, 2) {
            eprintln!("skipping GPU test: no multisampled multiview");
            return;
        }
        let formats = TargetFormats {
            samples: 2,
            ..TargetFormats::default()
        };
        let color = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("film-multiview-color"),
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
        // Three metres above the floor, looking straight down with -Z at the top. The eyes are
        // far apart, so a position rebuilt with the other eye's matrix would miss the patch.
        let pose = XrPose::new(
            Vec3::new(0.0, 3.0, 0.0),
            Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        );
        let views = XrStereoViews::from_head_pose(pose, 0.8, 0.9, 1.0);
        let eyes = [views.left_camera(), views.right_camera()];

        type Add = fn(&mut Scene, Vec3);
        let kinds: [(&str, Add); 6] = [
            ("lean mesh", |scene, at| {
                scene.add_mesh(tile(at, red()));
            }),
            ("coated mesh", |scene, at| {
                scene.add_mesh(tile(at, red().with_clearcoat(0.6, 0.3)));
            }),
            ("unlit mesh", |scene, at| {
                scene.add_mesh(tile(at, unlit(red())));
            }),
            ("fragment shader", |scene, at| {
                scene.add_mesh(shader_tile(
                    at,
                    ShaderMaterial::from_fragment(FRAGMENT_WGSL),
                ));
            }),
            ("full shader", |scene, at| {
                scene.add_mesh(shader_tile(at, ShaderMaterial::new(FULL_WGSL)));
            }),
            ("points", |scene, at| {
                let material = PointsMaterial::new([0.7, 0.03, 0.02], 0.4);
                scene.add_points(Points::new(vec![at], material));
            }),
        ];
        for (what, add) in kinds {
            let mut scene = lit_scene();
            add(&mut scene, GREY);
            add(&mut scene, COLOURED);
            let mut renderer = filmed_renderer(&gpu.device, formats);
            renderer.set_direct_exposure(0.9);
            assert!(
                renderer.can_encode_stereo_multiview(&gpu.device, &scene),
                "{what}"
            );
            let mut draw = |scene: &Scene| {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.encode_stereo_multiview_into(
                    &gpu.device,
                    &gpu.queue,
                    &mut encoder,
                    scene,
                    &views,
                    attachments.target(&view),
                );
                gpu.queue.submit([encoder.finish()]);
                read_layers(&gpu, &color)
            };
            let plain = draw(&scene);
            scene.set_film(Some(film()));
            let filmed = draw(&scene);
            for (eye, camera) in eyes.iter().enumerate() {
                let before = plain[eye].at(camera, GREY);
                assert!(is_coloured(before), "{what}, eye {eye}: {before:?} plain");
                let grey = filmed[eye].at(camera, GREY);
                assert!(is_grey(grey), "{what}, eye {eye}: {grey:?} outside");
                assert_eq!(
                    filmed[eye].at(camera, COLOURED),
                    plain[eye].at(camera, COLOURED),
                    "{what}, eye {eye}: inside"
                );
            }
        }
    }
}

/// The renderer keeps the vertices of lines and points that do not change, and writes only their
/// uniforms: a film that is switched on or off has to reach them all the same.
#[test]
fn a_film_reaches_lines_and_points_that_are_kept_on_the_gpu() {
    let Some(gpu) = gpu() else { return };
    let camera = camera();
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let red = [0.7, 0.03, 0.02];
    let segments: Vec<_> = (-30..30)
        .map(|i| GREY + Vec3::Z * 0.01 * i as f32)
        .map(|p| [p - Vec3::X * 0.3, p + Vec3::X * 0.3])
        .collect();
    let mut lines = lit_scene();
    lines.add_lines(LineSegments::new(&segments, [red[0], red[1], red[2], 1.0]));
    let mut points = lit_scene();
    points.add_points(Points::new(vec![GREY], PointsMaterial::new(red, 0.4)));
    for (what, mut scene) in [("lines", lines), ("points", points)] {
        let mut renderer = filmed_renderer(&gpu.device, formats);
        let mut colour = |scene: &Scene| {
            renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
            most_colour(&Frame(
                target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
            ))
        };
        for _ in 0..3 {
            assert!(colour(&scene) > 40, "{what} without a film");
        }
        scene.set_film(Some(Film::new()));
        for _ in 0..2 {
            assert!(colour(&scene) <= 2, "{what} with one");
        }
        scene.set_film(None);
        assert!(colour(&scene) > 40, "{what} without it again");
    }
}

#[cfg(feature = "dust-motes")]
#[test]
fn dust_motes_are_grey_outside_a_patch_and_keep_their_colour_inside() {
    use relic_core::DustMotesConfig;
    let Some(gpu) = gpu() else { return };
    let camera = camera();
    let mut scene = lit_scene();
    scene.set_dust_motes(Some(DustMotesConfig {
        bounds_min: [-1.0, -0.5, -1.0],
        bounds_max: [1.0, 0.5, 1.0],
        count: 400,
        mote_size: 0.06,
        glow_intensity: 2.0,
        tint: [1.0, 0.05, 0.03],
        ..DustMotesConfig::new()
    }));
    for output in [Output::Display, Output::Direct, Output::Composer] {
        scene.set_film(None);
        let plain = render(&gpu, &scene, &camera, output);
        assert!(most_colour(&plain) > 40, "{output:?} without a film");
        scene.set_film(Some(Film::new()));
        let filmed = render(&gpu, &scene, &camera, output);
        assert!(most_colour(&filmed) <= 2, "{output:?} with a film");
        assert!(
            filmed.0.as_chunks::<4>().0.iter().any(|p| p[0] > 20),
            "{output:?}: the grey motes are still there"
        );
        scene.set_film(Some(
            Film::new().with_patch(FilmPatch::new(Vec3::ZERO, 9.0)),
        ));
        let patched = render(&gpu, &scene, &camera, output);
        assert!(patched.0 == plain.0, "{output:?} inside a patch");
    }
}
