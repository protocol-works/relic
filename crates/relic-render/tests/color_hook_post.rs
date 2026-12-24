//! GPU tests for the colour hook in the stages of the [`EffectComposer`]: bent-normal occlusion,
//! screen-space reflections, volumetric clouds and aerial perspective.
//!
//! The surfaces are black, white or grey and shine by themselves, so that every colour in a
//! picture comes from the stage that is tested.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, Camera, ColorHookValues, DirectionalLight, EnvironmentConfig, EnvironmentMap,
    Geometry, Mesh, PerspectiveCamera, PlaneGeometry, Scene, StandardMaterial,
};
use relic_render::{
    ColorHook, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer,
    SsaoConfig, SsrConfig, TargetFormats, ToneMapping,
};

const SIZE: u32 = 128;

/// Keeps the colour within a sphere (`values[0]`: centre and radius) and shows the luminance
/// elsewhere, with a contrast (`values[1].x`).
const GREY_OUTSIDE: &str = "
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let kept = color_hook_data.values[0];
    return vec4<f32>(select(1.0, 0.0, distance(p, kept.xyz) < kept.w), 0.0, 0.0, 0.0);
}
fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    if (at.x == 0.0) { return rgb; }
    let l = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    return vec3<f32>(0.18 * pow(l / 0.18, color_hook_data.values[1].x));
}";
const IDENTITY: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";

/// Values of [`GREY_OUTSIDE`].
fn grey_outside(centre: Vec3, radius: f32, contrast: f32) -> Option<ColorHookValues> {
    let [x, y, z] = centre.to_array();
    Some(ColorHookValues::new([
        [x, y, z, radius],
        [contrast, 0.0, 0.0, 0.0],
    ]))
}

fn grey_everywhere() -> Option<ColorHookValues> {
    grey_outside(Vec3::ZERO, -1.0, 1.0)
}

#[derive(Clone)]
struct Shot {
    scene: Scene,
    camera: Camera,
    config: PostProcessConfig,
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

fn camera(eye: Vec3, target: Vec3) -> Camera {
    PerspectiveCamera::new(0.75, 1.0, 0.1, 2000.0)
        .look_at(eye, target)
        .into_camera()
}

/// Linear radiance, clamped to `1.0`.
fn bare() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
}

fn dark() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_studio_fill_intensity(0.0)
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
}

fn unlit(grey: f32) -> StandardMaterial {
    StandardMaterial {
        emissive: -1.0,
        ..StandardMaterial::new([grey; 3], 0.0, 1.0)
    }
}

fn block(size: Vec3, material: StandardMaterial, at: Vec3) -> Mesh {
    Mesh::new(Geometry::Box(size), material).with_position(at)
}

impl Shot {
    /// The picture with `hook` on the renderer and `values` on the scene.
    fn with(
        &self,
        gpu: &GpuContext,
        samples: u32,
        hook: Option<&str>,
        values: Option<ColorHookValues>,
    ) -> Frame {
        let mut scene = self.scene.clone();
        scene.set_color_hook_values(values);
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut composer = EffectComposer::with_config(device, SIZE, SIZE, samples, self.config);
        let mut renderer = Renderer::new(device, composer.hdr_formats());
        renderer.set_color_hook(hook.map(|wgsl| ColorHook::new(wgsl).expect("a valid hook")));
        let target = OffscreenTarget::new(device, SIZE, SIZE, TargetFormats::default());
        for _ in 0..2 {
            renderer.render_with_composer(
                &mut composer,
                device,
                queue,
                &scene,
                &self.camera,
                &target,
            );
        }
        Frame(target.read_rgba(device, queue).expect("readback"))
    }

    /// The picture without a hook. Checks that it has colours, that the hook takes all of them,
    /// and that a hook which does nothing, or has nothing to do, changes nothing.
    fn check(&self, gpu: &GpuContext, what: &str) {
        for samples in [1, 4] {
            let plain = self.with(gpu, samples, None, None);
            let colour = plain.most_colour();
            assert!(colour > 15, "{what}, {samples}x: {colour} plain");
            let idle = self.with(gpu, samples, Some(GREY_OUTSIDE), None);
            let off = idle.most_difference(&plain);
            assert!(off <= 1, "{what}, {samples}x: {off} without values");
            let same = self.with(gpu, samples, Some(IDENTITY), Some(ColorHookValues::EMPTY));
            let off = same.most_difference(&plain);
            assert!(off <= 1, "{what}, {samples}x: {off} with an identity");
            let grey = self.with(gpu, samples, Some(GREY_OUTSIDE), grey_everywhere());
            let colour = grey.most_colour();
            assert!(colour <= 2, "{what}, {samples}x: {colour} left");
            assert!(grey.brightest() > 15, "{what}, {samples}x: black");
            let kept = grey_outside(Vec3::ZERO, 1e9, 1.0);
            let kept = self.with(gpu, samples, Some(GREY_OUTSIDE), kept);
            let off = kept.most_difference(&plain);
            assert!(off <= 1, "{what}, {samples}x: {off} inside");
        }
    }
}

struct Frame(Vec<u8>);

impl Frame {
    /// The pixel that shows the world point `point`.
    fn at(&self, camera: &Camera, point: Vec3) -> [u8; 3] {
        let [x, y] = camera
            .project_to_screen(point, SIZE as f32, SIZE as f32)
            .expect("the point is in the picture");
        let i = ((y as u32 * SIZE + x as u32) * 4) as usize;
        [0, 1, 2].map(|c| self.0[i + c])
    }

    fn most_colour(&self) -> u8 {
        let pixels = self.0.as_chunks::<4>().0.iter();
        pixels
            .map(|p| spread([p[0], p[1], p[2]]))
            .max()
            .unwrap_or(0)
    }

    fn brightest(&self) -> u8 {
        let pixels = self.0.as_chunks::<4>().0.iter();
        pixels.map(|p| p[1]).max().unwrap_or(0)
    }

    fn most_difference(&self, other: &Self) -> u8 {
        let pairs = self.0.iter().zip(&other.0);
        pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
    }
}

/// How far a pixel is off grey.
fn spread(p: [u8; 3]) -> u8 {
    let [r, g, b] = p;
    r.max(g).max(b) - r.min(g).min(b)
}

/// A pale alcove whose corners the bent normals of a coloured environment tint.
fn alcove(occlusion: SsaoConfig) -> Shot {
    let mut scene = dark();
    for (size, at) in [
        (Vec3::new(12.0, 0.4, 12.0), Vec3::new(0.0, -0.2, 1.0)),
        (Vec3::new(8.0, 2.6, 0.5), Vec3::new(0.0, 1.1, -1.25)),
        (Vec3::new(0.6, 0.8, 0.6), Vec3::new(0.4, 0.4, -0.7)),
    ] {
        scene.add_mesh(block(size, unlit(0.8), at));
    }
    Shot {
        scene,
        camera: camera(Vec3::new(0.0, 0.9, 4.4), Vec3::new(0.0, 0.3, -0.9)),
        config: bare().with_ssao(
            occlusion
                .with_radius(1.1)
                .with_bent_normals(true)
                .with_multi_bounce(false),
        ),
    }
}

/// Bent normals steer light that is recoloured already by light that is not.
#[test]
fn bent_normals_steer_by_recoloured_light() {
    let Some(gpu) = gpu() else { return };
    // Red from the left, blue from the right.
    let sky = (0..64 * 32).map(|i| match (i % 64) / 16 {
        0 | 3 => [2.0, 0.1, 0.1],
        _ => [0.1, 0.1, 2.0],
    });
    let sky = EnvironmentMap::from_rgb_f32(64, 32, sky.collect());
    let environment = EnvironmentConfig::new(sky).with_skybox(false);
    for half_res in [false, true] {
        let shot = alcove(SsaoConfig::default().with_half_res(half_res));
        let mut lit_by_sky = alcove(SsaoConfig::default().with_half_res(half_res));
        lit_by_sky.scene.set_environment(Some(environment.clone()));
        lit_by_sky.check(&gpu, &format!("sky, half {half_res}"));

        let mut lit_by_ambient = shot;
        lit_by_ambient.scene.ambient_light = AmbientLight::new(0xff7030, 0.9);
        lit_by_ambient.check(&gpu, &format!("ambient light, half {half_res}"));

        // The place decides, not the view.
        let (inside, outside) = (Vec3::new(-0.6, 0.05, -0.95), Vec3::new(1.2, 0.05, -0.95));
        let kept = grey_outside(inside, 0.8, 1.0);
        let plain = lit_by_ambient.with(&gpu, 4, None, None);
        let split = lit_by_ambient.with(&gpu, 4, Some(GREY_OUTSIDE), kept);
        let camera = &lit_by_ambient.camera;
        assert!(spread(plain.at(camera, outside)) > 5);
        assert!(spread(plain.at(camera, inside)) > 5);
        assert!(spread(split.at(camera, outside)) <= 2);
        assert_eq!(split.at(camera, inside), plain.at(camera, inside));
    }
}

/// A red metal floor in the dark in front of a white wall: what it shows is the tinted reflection.
#[test]
fn screen_space_reflections_have_a_recoloured_tint() {
    let Some(gpu) = gpu() else { return };
    let mut scene = dark();
    scene.set_environment_intensity(0.0);
    let metal = StandardMaterial::new([0.8, 0.1, 0.05], 1.0, 0.08).with_rim(0.0);
    scene.add_mesh(Mesh::new(PlaneGeometry::new(12.0, 12.0), metal));
    scene.add_mesh(block(
        Vec3::new(4.0, 1.6, 0.1),
        unlit(0.8),
        Vec3::new(0.0, 0.8, -1.2),
    ));
    let shot = Shot {
        scene,
        camera: camera(Vec3::new(0.0, 1.6, 5.0), Vec3::new(0.0, 0.3, 0.0)),
        config: bare().with_ssr(SsrConfig::new()),
    };
    let unreflected = Shot {
        config: bare(),
        ..shot.clone()
    };
    let colour = unreflected.with(&gpu, 4, None, None).most_colour();
    assert!(colour <= 2, "the floor itself is black: {colour}");
    shot.check(&gpu, "reflections");

    let [inside, outside] = [-0.8, 0.8].map(|x| Vec3::new(x, 0.0, -0.4));
    let kept = grey_outside(inside, 0.7, 1.0);
    let plain = shot.with(&gpu, 4, None, None);
    let split = shot.with(&gpu, 4, Some(GREY_OUTSIDE), kept);
    assert!(spread(plain.at(&shot.camera, outside)) > 15);
    assert!(spread(split.at(&shot.camera, outside)) <= 2);
    assert_eq!(
        split.at(&shot.camera, inside),
        plain.at(&shot.camera, inside)
    );
}

/// Clouds before a black sky, lit by a red sun.
#[cfg(feature = "volumetric-clouds")]
#[test]
fn clouds_are_lit_by_recoloured_light() {
    let Some(gpu) = gpu() else { return };
    let mut scene = dark();
    scene.directional_light =
        DirectionalLight::new(Vec3::new(0.2, 0.8, -0.4), 2.0).with_color_hex(0xff4020);
    scene.volumetric_clouds = Some(relic_core::VolumetricCloudConfig::new().with_coverage(0.8));
    let shot = Shot {
        scene,
        camera: camera(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 6.0, -8.0)),
        config: bare(),
    };
    shot.check(&gpu, "sunlight");

    // The light of the sky, with none from the sun.
    let mut shot = shot;
    shot.scene.directional_light.intensity = 0.0;
    shot.scene.hemisphere_light = Some(relic_core::HemisphereLight::new(0xff4020, 0x000000, 4.0));
    shot.check(&gpu, "light of the zenith");
    shot.scene.hemisphere_light = Some(relic_core::HemisphereLight::new(0x000000, 0x000000, 0.0));
    shot.scene.background = [0.9, 0.2, 0.1];
    shot.scene.clear_color = Some([0.0; 3]);
    shot.check(&gpu, "light of the horizon");
}

#[cfg(feature = "aerial-perspective")]
mod aerial {
    use relic_core::{AerialPerspectiveConfig, AtmosphereConfig};

    use super::*;

    /// Black walls half a kilometre away that fill the picture but for a white one on the right,
    /// in air of `density`.
    fn walls(density: f32) -> (Shot, [Vec3; 2]) {
        let air = AerialPerspectiveConfig::new()
            .with_max_distance(1000.0)
            .with_density_scale(density);
        let mut scene = dark()
            .with_atmosphere(AtmosphereConfig::golden_hour().with_aerial_perspective(air))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.3, -1.0), 1.0));
        let at = [-150.0, 150.0].map(|x| Vec3::new(x, 0.0, -500.0));
        for (at, grey) in at.into_iter().zip([0.0, 1.0]) {
            scene.add_mesh(block(Vec3::new(300.0, 600.0, 1.0), unlit(grey), at));
        }
        let shot = Shot {
            scene,
            camera: camera(Vec3::ZERO, Vec3::NEG_Z),
            config: bare().with_exposure(0.25),
        };
        (shot, at)
    }

    #[test]
    fn the_air_is_recoloured_as_the_sky() {
        let Some(gpu) = gpu() else { return };
        let (shot, [black, _]) = walls(20.0);
        shot.check(&gpu, "air");

        // The sky behind it is far from every place, so the air before a kept wall is grey.
        let kept = grey_outside(black, 400.0, 1.0);
        let veiled = shot.with(&gpu, 4, Some(GREY_OUTSIDE), kept);
        let seen = veiled.at(&shot.camera, black);
        assert!(spread(seen) <= 2 && seen[0] > 8, "{seen:?}");
    }

    fn linear(p: [u8; 3]) -> [f32; 3] {
        p.map(|c| {
            let c = f32::from(c) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
    }

    /// A curve applies to the colour of deep air, by as much as there is of it.
    #[test]
    fn a_contrast_does_not_change_how_much_air_there_is() {
        let Some(gpu) = gpu() else { return };
        let exposure = 0.25;
        let (shot, [black, white]) = walls(5.0);
        let radiance = |frame: &Frame, at| linear(frame.at(&shot.camera, at)).map(|c| c / exposure);
        let plain = shot.with(&gpu, 4, None, None);
        let veil = radiance(&plain, black);
        let cover = 1.0 - (radiance(&plain, white)[1] - veil[1]);
        assert!((0.2..0.8).contains(&cover), "{cover} of the wall is hidden");

        let contrast = 1.6;
        let values = grey_outside(Vec3::ZERO, -1.0, contrast);
        let got = radiance(&shot.with(&gpu, 4, Some(GREY_OUTSIDE), values), black)[1];
        let luminance = (veil[0] * 0.2126 + veil[1] * 0.7152 + veil[2] * 0.0722) / cover;
        let want = 0.18 * (luminance / 0.18).powf(contrast) * cover;
        assert!((got / want - 1.0).abs() < 0.08, "{got} for {want}");
    }
}
