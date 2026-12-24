//! GPU tests for a [`ColorHook`] in everything around the meshes of a scene: points, sprites, wide
//! lines, mirrors, decals, terrain, grass, dust motes, water and skies.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, AtmosphereConfig, Camera, ColorHookValues, Decal, DirectionalLight,
    EnvironmentConfig, EnvironmentMap, Fog, Mesh, OrthographicCamera, PerspectiveCamera,
    PlaneGeometry, Points, PointsMaterial, Reflector, Scene, Sprite, StandardMaterial, Texture2D,
    Water, WaterSurface,
};
use relic_render::{
    ColorHook, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats, ToneMapping,
};

const SIZE: u32 = 128;

/// Changes nothing.
const IDENTITY: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";
/// Grey outside the sphere `values[0]` (centre and radius), the scene's own colour inside.
const REGION: &str = "
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let ball = color_hook_data.values[0];
    return vec4<f32>(clamp((ball.w - distance(p, ball.xyz)) * 2.5, 0.0, 1.0), 0.0, 0.0, 0.0);
}
fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return mix(vec3<f32>(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722))), rgb, at.x);
}";
/// A quarter of the light. Drawn twice, it would be a sixteenth.
const QUARTER: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * 0.25;
}";
/// More contrast, which is not the same before and after light is weighted by its coverage.
const SQUARE: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return rgb * rgb;
}";

/// Where the grey copy of an object stands, and the coloured one.
const GREY: Vec3 = Vec3::new(-0.5, 0.0, 0.0);
const COLOURED: Vec3 = Vec3::new(0.5, 0.0, 0.0);
const RED: [f32; 3] = [0.7, 0.03, 0.02];

fn ball(centre: Vec3, radius: f32) -> ColorHookValues {
    ColorHookValues::new([[centre.x, centre.y, centre.z, radius]])
}

/// Holds the object at [`COLOURED`] and not the one at [`GREY`].
fn around_coloured() -> ColorHookValues {
    ball(COLOURED, 0.9)
}

/// Grey everywhere.
fn nowhere() -> ColorHookValues {
    ball(Vec3::ZERO, -1.0)
}

/// Coloured everywhere: holds the sky too, which counts as a million units away.
fn everywhere() -> ColorHookValues {
    ball(Vec3::ZERO, 1e7)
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

const OUTPUTS: [Output; 3] = [Output::Display, Output::Direct, Output::Composer];

struct Frame(Vec<u8>);

impl Frame {
    /// Colour at the projection of the world point `point`.
    fn at(&self, camera: &Camera, point: Vec3) -> [i32; 3] {
        let size = SIZE as f32;
        let [x, y] = camera
            .project_to_screen(point, size, size)
            .expect("a point on screen");
        let i = (((y as u32).min(SIZE - 1) * SIZE + (x as u32).min(SIZE - 1)) * 4) as usize;
        [0, 1, 2].map(|c| i32::from(self.0[i + c]))
    }

    /// The most any pixel is off grey.
    fn most_colour(&self) -> u8 {
        let spread = |[r, g, b, _]: &[u8; 4]| r.max(g).max(b) - r.min(g).min(b);
        let pixels = self.0.as_chunks::<4>().0;
        pixels.iter().map(spread).max().unwrap_or(0)
    }

    fn brightest(&self) -> u8 {
        self.0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0])
            .max()
            .unwrap_or(0)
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

fn is_close(a: [i32; 3], b: [i32; 3]) -> bool {
    a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= 1)
}

/// The linear red of an 8-bit sRGB pixel.
fn linear_red(p: [i32; 3]) -> f32 {
    let c = p[0] as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// A renderer with one hook, and the composer it draws into for [`Output::Composer`].
struct Studio {
    // Boxed: a few of either are too large for the stack of a test.
    renderer: Box<Renderer>,
    composer: Option<Box<EffectComposer>>,
}

impl Studio {
    fn new(gpu: &GpuContext, output: Output, code: Option<&str>) -> Self {
        let config = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_tone_mapping(ToneMapping::None);
        let formats = TargetFormats::default();
        let composer = (output == Output::Composer).then(|| {
            let samples = formats.samples;
            Box::new(EffectComposer::with_config(
                &gpu.device,
                SIZE,
                SIZE,
                samples,
                config,
            ))
        });
        let formats = composer
            .as_ref()
            .map_or(formats, |composer| composer.hdr_formats());
        let mut renderer = Box::new(Renderer::new(&gpu.device, formats));
        if output == Output::Direct {
            renderer.set_direct_exposure(0.9);
        }
        renderer.set_color_hook(code.map(|code| ColorHook::new(code).expect("a valid hook")));
        Self { renderer, composer }
    }

    fn shoot(
        &mut self,
        gpu: &GpuContext,
        scene: &Scene,
        values: Option<ColorHookValues>,
        camera: &Camera,
    ) -> Frame {
        let mut scene = scene.clone();
        scene.set_color_hook_values(values);
        let (device, queue) = (&gpu.device, &gpu.queue);
        let target = OffscreenTarget::new(device, SIZE, SIZE, TargetFormats::default());
        match &mut self.composer {
            Some(composer) => self
                .renderer
                .render_with_composer(composer, device, queue, &scene, camera, &target),
            None => self.renderer.render(device, queue, &scene, camera, &target),
        }
        Frame(target.read_rgba(device, queue).expect("readback"))
    }
}

/// The same scene without a hook, with one that changes nothing, and with [`REGION`].
struct Studios {
    output: Output,
    plain: Studio,
    identity: Studio,
    region: Studio,
}

impl Studios {
    fn all(gpu: &GpuContext) -> [Self; 3] {
        OUTPUTS.map(|output| Self {
            output,
            plain: Studio::new(gpu, output, None),
            identity: Studio::new(gpu, output, Some(IDENTITY)),
            region: Studio::new(gpu, output, Some(REGION)),
        })
    }

    /// The picture without a hook, after making sure that the hook that changes nothing, a hook
    /// without values and one that keeps every colour show the same.
    fn plain(&mut self, gpu: &GpuContext, what: &str, scene: &Scene, camera: &Camera) -> Frame {
        let plain = self.plain.shoot(gpu, scene, None, camera);
        let empty = Some(ColorHookValues::EMPTY);
        let same = [
            ("identity", self.identity.shoot(gpu, scene, empty, camera)),
            ("no values", self.region.shoot(gpu, scene, None, camera)),
            (
                "inside",
                self.region.shoot(gpu, scene, Some(everywhere()), camera),
            ),
        ];
        for (hook, frame) in same {
            let off = frame.most_difference(&plain);
            assert!(off <= 1, "{what}, {:?}, {hook}: {off} off", self.output);
        }
        plain
    }

    /// What `add` places at [`GREY`] is grey and at [`COLOURED`] keeps its colour.
    fn check(&mut self, gpu: &GpuContext, what: &str, add: &dyn Fn(&mut Scene, Vec3)) {
        self.check_from(gpu, what, &from_above(6.0), add);
    }

    fn check_from(
        &mut self,
        gpu: &GpuContext,
        what: &str,
        camera: &Camera,
        add: &dyn Fn(&mut Scene, Vec3),
    ) {
        let what = format!("{what}, {:?}", self.output);
        let mut scene = lit_scene();
        add(&mut scene, GREY);
        add(&mut scene, COLOURED);
        let plain = self.plain(gpu, &what, &scene, camera);
        let hooked = self
            .region
            .shoot(gpu, &scene, Some(around_coloured()), camera);
        let before = plain.at(camera, GREY);
        assert!(is_coloured(before), "{what}: {before:?} without a hook");
        let outside = hooked.at(camera, GREY);
        assert!(is_grey(outside), "{what}: {outside:?} outside");
        let (inside, before) = (hooked.at(camera, COLOURED), plain.at(camera, COLOURED));
        assert!(
            is_close(inside, before),
            "{what}: {inside:?} for {before:?}"
        );
    }

    /// No pixel of `scene` keeps any colour without a region.
    fn check_all_grey(&mut self, gpu: &GpuContext, what: &str, scene: &Scene, camera: &Camera) {
        let plain = self.plain(gpu, what, scene, camera).most_colour();
        assert!(plain > 20, "{what}, {:?}: {plain} plain", self.output);
        let grey = self.region.shoot(gpu, scene, Some(nowhere()), camera);
        let left = grey.most_colour();
        assert!(left <= 2, "{what}, {:?}: {left} left", self.output);
        assert!(grey.brightest() > 20, "{what}, {:?}: black", self.output);
    }
}

/// Looks straight down at the `x, z` square from `-1` to `1`.
fn from_above(height: f32) -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::Y * height,
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

fn looking(eye: Vec3, target: Vec3) -> Camera {
    PerspectiveCamera::new(0.9, 1.0, 0.1, 2000.0)
        .look_at(eye, target)
        .into_camera()
}

fn lit_scene() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.6))
        .with_directional_light(DirectionalLight::new(Vec3::new(1.0, 1.0, 0.4), 1.0))
}

fn sunset() -> EnvironmentConfig {
    let sky = EnvironmentMap::sunset_sky(32, 16, Vec3::new(-0.4, 0.75, 0.5));
    EnvironmentConfig::new(sky)
}

/// A plate that shows the same `grey` in every light.
fn plate(size: f32, grey: f32) -> Mesh {
    let mut paint = StandardMaterial::new([grey; 3], 0.0, 1.0);
    paint.emissive = -1.0;
    Mesh::new(
        PlaneGeometry::new(size, size),
        paint.with_double_sided(true),
    )
}

fn red_points(at: Vec3) -> Points {
    Points::new(vec![at], PointsMaterial::new(RED, 0.4))
}

fn red_water(at: Vec3) -> Water {
    let mut surface = WaterSurface::lake();
    surface.deep_color = [0.8, 0.02, 0.02];
    surface.shallow_color = [0.8, 0.02, 0.02];
    Water::new(0.6, 0.6).with_surface(surface).with_position(at)
}

/// Lies on the ground at `at`.
fn on_the_ground(decal: Decal, at: Vec3) -> Decal {
    decal
        .with_xyz(at.x, at.y, at.z)
        .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with_size(0.5, 0.5, 0.5)
}

fn red_texture() -> Texture2D {
    Texture2D::from_rgba8(1, 1, vec![220, 20, 16, 255])
}

/// Fog that has fully set in, of the colour the objects have elsewhere.
fn add_fog(scene: &mut Scene) {
    scene.set_fog(Some(Fog::from_linear(RED, 0.0, 1.0)));
}

#[test]
fn points_sprites_and_wide_lines_are_grey_outside_the_region() {
    let Some(gpu) = gpu() else { return };
    for studios in &mut Studios::all(&gpu) {
        studios.check(&gpu, "points", &|scene, at| {
            scene.add_points(red_points(at));
        });
        studios.check(&gpu, "points in fog", &|scene, at| {
            add_fog(scene);
            scene.add_points(Points::new(vec![at], PointsMaterial::new([0.5; 3], 0.4)));
        });
        studios.check(&gpu, "sprites", &|scene, at| {
            let [r, g, b] = RED;
            scene.add_sprite(Sprite::new(Vec2::splat(0.4), [r, g, b, 1.0]).with_position(at));
        });
        studios.check(&gpu, "sprites in fog", &|scene, at| {
            add_fog(scene);
            scene.add_sprite(Sprite::new(Vec2::splat(0.4), [0.5, 0.5, 0.5, 1.0]).with_position(at));
        });
        #[cfg(feature = "wide-lines")]
        for (what, [r, g, b], fog) in [
            ("wide lines", RED, false),
            ("wide lines in fog", [0.5; 3], true),
        ] {
            studios.check(&gpu, what, &|scene, at| {
                if fog {
                    add_fog(scene);
                }
                let line = [at - Vec3::Z * 0.2, at + Vec3::Z * 0.2];
                let lines = relic_core::LineSegments::new(&[line], [r, g, b, 1.0]);
                scene.add_lines(lines.with_width_px(12.0));
            });
        }
    }
}

/// The renderer keeps the vertices of points and wide lines that do not change.
#[test]
fn values_that_come_and_go_reach_what_is_kept_on_the_gpu() {
    let Some(gpu) = gpu() else { return };
    let camera = from_above(6.0);
    let mut points = lit_scene();
    points.add_points(red_points(GREY));
    let scenes = [
        ("points", points),
        #[cfg(feature = "wide-lines")]
        ("wide lines", {
            let mut lines = lit_scene();
            let line = [GREY - Vec3::Z * 0.2, GREY + Vec3::Z * 0.2];
            let line = relic_core::LineSegments::new(&[line], [0.7, 0.03, 0.02, 1.0]);
            lines.add_lines(line.with_width_px(12.0));
            lines
        }),
    ];
    for (what, scene) in scenes {
        let mut studio = Studio::new(&gpu, Output::Display, Some(REGION));
        let mut colour = |values| studio.shoot(&gpu, &scene, values, &camera).most_colour();
        for _ in 0..3 {
            assert!(colour(None) > 40, "{what} without values");
        }
        for _ in 0..2 {
            assert!(colour(Some(nowhere())) <= 2, "{what} with values");
        }
        assert!(colour(None) > 40, "{what} without them again");
    }
}

#[test]
fn decals_are_grey_outside_the_region() {
    let Some(gpu) = gpu() else { return };
    for studios in &mut Studios::all(&gpu) {
        studios.check(&gpu, "decal", &|scene, at| {
            let map = scene.add_texture(red_texture());
            scene.add_mesh(plate(0.6, 0.5).with_position(at));
            scene.add_decal(on_the_ground(Decal::new(map), at));
        });
        studios.check(&gpu, "stain", &|scene, at| {
            let map = scene.add_texture(red_texture());
            scene.add_mesh(plate(0.6, 0.5).with_position(at));
            scene.add_decal(on_the_ground(
                Decal::weathering(map).with_stain_opacity(0.9),
                at,
            ));
        });
        studios.check(&gpu, "shine", &|scene, at| {
            scene.set_directional_light(DirectionalLight::new(Vec3::Y, 1.0));
            scene.directional_light.color = [1.0, 0.03, 0.02];
            scene.ambient_light.color = [1.0, 0.03, 0.02];
            let map = scene.add_texture(red_texture());
            scene.add_mesh(plate(0.6, 0.0).with_position(at));
            let wet = Decal::weathering(map)
                .with_stain_opacity(0.0)
                .with_wetness(1.0)
                .with_roughness(0.3);
            scene.add_decal(on_the_ground(wet, at));
        });
    }
}

/// The stain and the shine of a weathering decal over black ground: half the opacity is half the
/// light, whatever the hook does with it.
#[test]
fn a_hook_with_contrast_leaves_the_coverage_of_a_weathering_decal_alone() {
    let Some(gpu) = gpu() else { return };
    let camera = from_above(6.0);
    for code in [IDENTITY, SQUARE] {
        let mut studio = Studio::new(&gpu, Output::Composer, Some(code));
        for (what, stain_opacity, wetness) in [("stain", 0.8, 0.0), ("shine", 0.0, 1.0)] {
            let mut shown = |opacity: f32| {
                let sun = DirectionalLight::new(Vec3::Y, 0.9);
                let mut scene = lit_scene().with_directional_light(sun);
                let map = scene.add_texture(red_texture());
                scene.add_mesh(plate(0.6, 0.0));
                let decal = Decal::weathering(map)
                    .with_stain_opacity(stain_opacity)
                    .with_wetness(wetness)
                    .with_roughness(0.3)
                    .with_opacity(opacity);
                scene.add_decal(on_the_ground(decal, Vec3::ZERO));
                let values = Some(ColorHookValues::EMPTY);
                linear_red(
                    studio
                        .shoot(&gpu, &scene, values, &camera)
                        .at(&camera, Vec3::ZERO),
                )
            };
            let (full, half) = (shown(1.0), shown(0.5));
            assert!(full > 0.02 && full < 0.99, "{what}, {code}: {full}");
            assert!(
                (half / full - 0.5).abs() < 0.03,
                "{what}, {code}: {half} of {full}"
            );
        }
    }
}

/// What hangs over the mirrors at [`GREY`] and [`COLOURED`], close enough for the region around the
/// mirror to hold it too, and a camera below it.
fn add_mirror(scene: &mut Scene, at: Vec3, tint: [f32; 3], [r, g, b]: [f32; 3]) {
    let above = Sprite::new(Vec2::splat(0.6), [r, g, b, 1.0]);
    scene.add_sprite(above.with_position(at + Vec3::Y * 0.3));
    let mut mirror = Reflector::new(0.6, 0.6).with_position(at);
    mirror.reflectivity = 1.0;
    mirror.color = tint;
    scene.add_reflector(mirror);
}

#[test]
fn mirrors_are_grey_outside_the_region() {
    let Some(gpu) = gpu() else { return };
    let camera = from_above(0.2);
    for studios in &mut Studios::all(&gpu) {
        for (what, tint, above) in [
            ("a tinted mirror", RED, [0.9; 3]),
            ("a mirror image", [1.0; 3], RED),
        ] {
            studios.check_from(&gpu, what, &camera, &|scene, at| {
                add_mirror(scene, at, tint, above);
            });
        }
        studios.check_from(&gpu, "a mirror in fog", &camera, &|scene, at| {
            // It has set in fully before the mirror, which is 0.2 away.
            scene.set_fog(Some(Fog::from_linear(RED, 0.0, 0.1)));
            add_mirror(scene, at, [1.0; 3], [0.5; 3]);
        });
    }
}

/// The image in a mirror and the ground under water were recoloured when they were drawn.
#[test]
fn what_a_mirror_or_water_shows_is_recoloured_once() {
    let Some(gpu) = gpu() else { return };
    let values = Some(ColorHookValues::EMPTY);

    let below = from_above(0.2);
    let mut scene = lit_scene();
    add_mirror(&mut scene, Vec3::ZERO, [1.0; 3], [0.8; 3]);
    let [plain, hooked] = [None, Some(QUARTER)].map(|code| {
        let mut studio = Studio::new(&gpu, Output::Composer, code);
        linear_red(
            studio
                .shoot(&gpu, &scene, values, &below)
                .at(&below, Vec3::ZERO),
        )
    });
    assert!(plain > 0.5, "{plain}");
    assert!((hooked / plain - 0.25).abs() < 0.01, "{hooked} of {plain}");

    let camera = from_above(6.0);
    let mut studio = Studio::new(&gpu, Output::Composer, Some(QUARTER));
    let mut ground = lit_scene();
    ground.add_mesh(plate(1.0, 0.8).with_position(Vec3::Y * -0.1));
    let mut surface = WaterSurface::lake()
        .with_reflectivity(0.0)
        .with_distortion(0.0)
        .with_clarity(1000.0)
        .with_shore_softness(0.0);
    surface.shallow_color = [1.0; 3];
    let mut flooded = ground.clone();
    flooded.add_water(Water::new(0.6, 0.6).with_surface(surface));
    let [dry, wet] = [&ground, &flooded].map(|scene| {
        linear_red(
            studio
                .shoot(&gpu, scene, values, &camera)
                .at(&camera, Vec3::ZERO),
        )
    });
    assert!(dry > 0.05, "{dry}");
    assert!((wet / dry - 1.0).abs() < 0.03, "{wet} through water, {dry}");
}

#[test]
fn water_is_grey_outside_the_region() {
    let Some(gpu) = gpu() else { return };
    let white_over_ground = |scene: &mut Scene, at: Vec3| {
        scene.add_mesh(plate(0.6, 0.8).with_position(at - Vec3::Y * 0.4));
    };
    for studios in &mut Studios::all(&gpu) {
        studios.check(&gpu, "deep water", &|scene, at| {
            scene.add_water(red_water(at));
        });
        studios.check(&gpu, "shallow water", &|scene, at| {
            white_over_ground(scene, at);
            let mut water = red_water(at);
            water.surface.deep_color = [0.0; 3];
            water.surface.clarity = 1.0;
            scene.add_water(water);
        });
        studios.check(&gpu, "water in fog", &|scene, at| {
            add_fog(scene);
            let mut water = red_water(at);
            water.surface.deep_color = [0.4; 3];
            scene.add_water(water);
        });
        #[cfg(feature = "water-caustics")]
        studios.check(&gpu, "water with caustics", &|scene, at| {
            white_over_ground(scene, at);
            let mut water = red_water(at);
            water.surface = water.surface.with_caustics(1.0);
            water.surface.clarity = 1.0;
            scene.add_water(water);
        });
    }
}

/// A lake over a pale ground, seen from above and from below, under a plain and a pictured sky.
/// Nothing but the water, the sky and the light has a colour.
#[test]
fn no_part_of_the_look_of_water_keeps_a_colour() {
    let Some(gpu) = gpu() else { return };
    let above = looking(Vec3::new(0.0, 1.5, 6.0), Vec3::new(0.0, 0.0, -2.0));
    // At the edge of the window to the sky, with the sun in it.
    let below = looking(Vec3::new(0.0, -1.5, 1.0), Vec3::new(0.0, 0.0, -0.5));
    // Far enough along that the surface mirrors the part of the ground that is in the picture.
    let along = looking(Vec3::new(0.0, -1.0, 4.0), Vec3::new(0.0, -1.2, -2.0));
    let mut lake = lit_scene().with_background(0x2050c0);
    lake.set_clear_color(Some([0.2; 3]));
    lake.directional_light = DirectionalLight::new(Vec3::new(0.0, 1.0, -0.9), 1.0);
    lake.directional_light.color = [1.0, 0.5, 0.2];
    lake.add_mesh(plate(60.0, 0.6).with_position(Vec3::Y * -2.5));
    lake.add_mesh(plate(1.5, 0.9).with_position(Vec3::new(0.5, 0.8, -1.0)));
    let mut surface = WaterSurface::lake()
        .with_reflectivity(0.1)
        .with_clarity(8.0);
    surface.shallow_color = [0.1, 0.7, 0.8];
    #[cfg(feature = "water-caustics")]
    let surface = surface.with_caustics(1.0).with_shoreline_foam(1.0);
    let mut plain = lake.clone();
    plain.add_water(Water::new(40.0, 40.0).with_surface(surface));
    let pictured = plain.clone().with_environment(sunset());
    // The ground comes up through the surface: a shore, with foam where that is compiled in.
    let mut shore = lake;
    let bank = plate(60.0, 0.6).with_rotation(Quat::from_rotation_z(0.12));
    shore.add_mesh(bank);
    shore.add_water(Water::new(40.0, 40.0).with_surface(surface));
    #[cfg(feature = "water-ripples")]
    shore.add_water(
        Water::new(3.0, 3.0)
            .with_surface(surface.with_ripples_sim(true))
            .with_position(Vec3::Y * 0.3),
    );
    for studios in &mut Studios::all(&gpu) {
        studios.check_all_grey(&gpu, "from above", &plain, &above);
        studios.check_all_grey(&gpu, "from below", &plain, &below);
        studios.check_all_grey(&gpu, "along the ground", &plain, &along);
        studios.check_all_grey(&gpu, "a shore", &shore, &above);
        // The bed and the plate are lit by nothing, so they stay grey under a coloured sky.
        studios.check_all_grey(&gpu, "from above, under a sky", &pictured, &above);
        studios.check_all_grey(&gpu, "from below, under a sky", &pictured, &below);
    }
}

#[test]
fn skies_terrain_and_grass_are_grey_outside_the_region() {
    let Some(gpu) = gpu() else { return };
    let high = looking(Vec3::new(0.0, 60.0, 90.0), Vec3::new(0.0, 45.0, 0.0));
    let mut scenes = vec![
        ("skybox", high, lit_scene().with_environment(sunset())),
        (
            "atmosphere",
            high,
            lit_scene().with_atmosphere(AtmosphereConfig::golden_hour()),
        ),
    ];
    #[cfg(feature = "terrain-clipmaps")]
    {
        let ground = std::sync::Arc::new(relic_core::HeightField::procedural(64, 7));
        let terrain = relic_core::TerrainConfig::new(ground)
            .with_world_size(800.0)
            .with_max_height(40.0);
        scenes.push(("terrain", high, lit_scene().with_terrain(terrain)));
    }
    #[cfg(feature = "grass-blades")]
    {
        // Few blades: a dense field differs in some pixels from frame to frame, without any hook.
        let grass = relic_core::GrassFieldConfig::new()
            .with_area_size([16.0, 16.0])
            .with_blade_count(2_000)
            .with_blade_height(0.65);
        let low = looking(Vec3::new(0.0, 2.2, 5.5), Vec3::new(0.0, 0.3, 0.0));
        scenes.push(("grass", low, lit_scene().with_grass(grass)));
    }
    for studios in &mut Studios::all(&gpu) {
        for (what, camera, scene) in &mut scenes {
            studios.check_all_grey(&gpu, what, scene, camera);
            // A region around the eye holds none of the sky.
            if matches!(*what, "skybox" | "atmosphere") {
                let near = Some(ball(camera.eye, 1000.0));
                let sky = studios.region.shoot(&gpu, scene, near, camera);
                assert!(sky.most_colour() <= 2, "{what}: the sky is far away");
            } else {
                add_fog(scene);
                studios.check_all_grey(&gpu, what, scene, camera);
                scene.set_fog(None);
            }
        }
    }
}

/// The light that a sky sheds on the scene is not a colour that anything shows yet.
#[test]
fn light_baked_from_a_sky_keeps_its_colour() {
    let Some(gpu) = gpu() else { return };
    let camera = looking(Vec3::new(0.0, 3.0, 0.1), Vec3::ZERO);
    let mut scene = Scene::new().with_atmosphere(AtmosphereConfig::golden_hour());
    let pale = StandardMaterial::new([0.8; 3], 0.0, 0.9);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(1.0, 1.0), pale));
    let mut plain = Studio::new(&gpu, Output::Display, None);
    let mut hooked = Studio::new(&gpu, Output::Display, Some(REGION));
    let plain = plain.shoot(&gpu, &scene, None, &camera);
    let hooked = hooked.shoot(&gpu, &scene, Some(ball(Vec3::ZERO, 4.0)), &camera);
    let [plain, hooked] = [plain, hooked].map(|frame| frame.at(&camera, Vec3::ZERO));
    assert!(!is_grey(plain), "{plain:?}");
    assert!(is_close(plain, hooked), "{hooked:?} for {plain:?}");
}

#[cfg(feature = "dust-motes")]
#[test]
fn dust_motes_are_grey_outside_the_region() {
    let Some(gpu) = gpu() else { return };
    let camera = from_above(6.0);
    let mut scene = lit_scene();
    scene.set_dust_motes(Some(relic_core::DustMotesConfig {
        bounds_min: [-1.0, -0.5, -1.0],
        bounds_max: [1.0, 0.5, 1.0],
        count: 400,
        mote_size: 0.06,
        glow_intensity: 2.0,
        tint: [1.0, 0.05, 0.03],
        ..relic_core::DustMotesConfig::new()
    }));
    for studios in &mut Studios::all(&gpu) {
        studios.check_all_grey(&gpu, "dust motes", &scene, &camera);
    }
}

/// Both eyes in one pass, exposed and tone-mapped in the shaders, as a headset draws.
#[cfg(feature = "xr")]
mod multiview {
    use relic_core::{XrPose, XrStereoViews};
    use relic_render::{
        GpuContextOptions, StereoMultiviewAttachments, supports_multiview_samples, wgpu,
    };

    use super::*;

    const LAYERS: wgpu::Extent3d = wgpu::Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 2,
    };

    fn read_layers(gpu: &GpuContext, texture: &wgpu::Texture) -> [Frame; 2] {
        let bytes_per_row = SIZE * 4;
        assert_eq!(bytes_per_row % 256, 0, "a row needs no padding");
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("color-hook-multiview-readback"),
            size: u64::from(bytes_per_row * SIZE * 2),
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
                    rows_per_image: Some(SIZE),
                },
            },
            LAYERS,
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = slice.get_mapped_range().expect("range");
        let (left, right) = mapped.split_at((bytes_per_row * SIZE) as usize);
        [Frame(left.to_vec()), Frame(right.to_vec())]
    }

    #[test]
    fn both_eyes_are_grey_outside_the_region() {
        let options = GpuContextOptions::new().with_multiview(true);
        let Ok(gpu) = GpuContext::headless_with(options) else {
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
            label: Some("color-hook-multiview-color"),
            size: LAYERS,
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
        let attachments = StereoMultiviewAttachments::new(&gpu.device, SIZE, SIZE, formats);
        // The eyes are far apart, so that one eye's matrix would miss the region of the other.
        let looking = |rotation| {
            let pose = XrPose::new(Vec3::new(0.0, 3.0, 0.0), rotation);
            XrStereoViews::from_head_pose(pose, 0.8, 0.9, 1.0)
        };
        let down = looking(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2));
        let ahead = looking(Quat::from_rotation_x(0.2));
        let draw = |scene: &Scene, code: Option<&str>, views: &XrStereoViews, what: &str| {
            let mut renderer = Renderer::new(&gpu.device, formats);
            renderer.set_direct_exposure(0.9);
            renderer.set_water_scene_capture(false);
            renderer.set_color_hook(code.map(|code| ColorHook::new(code).expect("a valid hook")));
            assert!(
                renderer.can_encode_stereo_multiview(&gpu.device, scene),
                "{what}"
            );
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_stereo_multiview_into(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                scene,
                views,
                attachments.target(&view),
            );
            gpu.queue.submit([encoder.finish()]);
            read_layers(&gpu, &color)
        };

        let mut points = lit_scene();
        points.add_points(red_points(GREY));
        points.add_points(red_points(COLOURED));
        let mut water = lit_scene();
        water.add_water(red_water(GREY));
        water.add_water(red_water(COLOURED));
        for (what, scene) in [("points", points), ("water", water)] {
            let plain = draw(&scene, None, &down, what);
            let hooked = scene.with_color_hook_values(around_coloured());
            let same = draw(&hooked, Some(IDENTITY), &down, what);
            let hooked = draw(&hooked, Some(REGION), &down, what);
            for (eye, camera) in [down.left_camera(), down.right_camera()].iter().enumerate() {
                let off = same[eye].most_difference(&plain[eye]);
                assert!(off <= 1, "{what}, eye {eye}: identity is {off} off");
                let before = plain[eye].at(camera, GREY);
                assert!(is_coloured(before), "{what}, eye {eye}: {before:?} plain");
                let outside = hooked[eye].at(camera, GREY);
                assert!(is_grey(outside), "{what}, eye {eye}: {outside:?} outside");
                let [inside, before] = [&hooked, &plain].map(|f| f[eye].at(camera, COLOURED));
                assert!(is_close(inside, before), "{what}, eye {eye}: {inside:?}");
            }
        }

        let skies = [
            ("skybox", lit_scene().with_environment(sunset())),
            (
                "atmosphere",
                lit_scene().with_atmosphere(AtmosphereConfig::golden_hour()),
            ),
        ];
        for (what, scene) in skies {
            let plain = draw(&scene, None, &ahead, what);
            let hooked = scene.with_color_hook_values(nowhere());
            let same = draw(&hooked, Some(IDENTITY), &ahead, what);
            let hooked = draw(&hooked, Some(REGION), &ahead, what);
            for eye in [0, 1] {
                assert!(plain[eye].most_colour() > 20, "{what}, eye {eye}: plain");
                assert!(same[eye].most_difference(&plain[eye]) <= 1, "{what}, {eye}");
                let left = hooked[eye].most_colour();
                assert!(left <= 2, "{what}, eye {eye}: {left} left");
                assert!(hooked[eye].brightest() > 20, "{what}, eye {eye}: black");
            }
        }
    }
}
