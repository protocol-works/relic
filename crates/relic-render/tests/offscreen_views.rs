//! GPU tests for the views drawn ahead of the main one: user render targets shown as material
//! maps, planar mirrors, shadow catchers, and cube-camera reflection probes.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::sync::Arc;

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, CubeCamera, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Mesh, PerspectiveCamera, PlaneGeometry, Reflector, RefreshPolicy, RenderTarget,
    Scene, ShadowMaterial, SphereGeometry, SpotLight, StandardMaterial,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
};

const W: u32 = 256;
const H: u32 = 192;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    fn px(&self, x: u32, y: u32) -> [f32; 3] {
        let i = ((y.min(H - 1) * W + x.min(W - 1)) * 4) as usize;
        [
            f32::from(self.rgba[i]),
            f32::from(self.rgba[i + 1]),
            f32::from(self.rgba[i + 2]),
        ]
    }

    /// Mean color of the `(2r + 1)²` block around the projection of `world`.
    fn at(&self, camera: &Camera, world: Vec3, r: i32) -> [f32; 3] {
        let [sx, sy] = camera
            .project_to_screen(world, W as f32, H as f32)
            .expect("point projects on screen");
        let mut sum = [0.0_f32; 3];
        let mut n = 0.0;
        for dy in -r..=r {
            for dx in -r..=r {
                let p = self.px(
                    (sx as i32 + dx).max(0) as u32,
                    (sy as i32 + dy).max(0) as u32,
                );
                for c in 0..3 {
                    sum[c] += p[c];
                }
                n += 1.0;
            }
        }
        sum.map(|s| s / n)
    }
}

struct Rig<'a> {
    gpu: &'a GpuContext,
    renderer: Renderer,
    composer: EffectComposer,
    output: OffscreenTarget,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a GpuContext) -> Self {
        let output = OffscreenTarget::new(
            &gpu.device,
            W,
            H,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let config = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa();
        let composer = EffectComposer::with_config(&gpu.device, W, H, 1, config);
        Self {
            gpu,
            renderer,
            composer,
            output,
        }
    }

    fn render(&mut self, scene: &Scene, camera: &Camera) -> Frame {
        self.renderer.render_with_composer(
            &mut self.composer,
            &self.gpu.device,
            &self.gpu.queue,
            scene,
            camera,
            &self.output,
        );
        let rgba = self
            .output
            .read_rgba(&self.gpu.device, &self.gpu.queue)
            .expect("readback");
        Frame { rgba }
    }
}

/// Renders without a composer, straight into an sRGB target.
fn render_direct(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene, cam: &Camera) -> Frame {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, scene, cam, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    Frame { rgba }
}

fn luma(p: [f32; 3]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

fn camera() -> Camera {
    PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.5, 5.0), Vec3::ZERO)
        .into_camera()
}

/// A scene with every built-in light and the analytic studio reflections switched off, so a test
/// sees only what it adds.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

fn glow(color: [f32; 3]) -> StandardMaterial {
    StandardMaterial::emissive(color, 1.0).with_rim(0.0)
}

const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

/// A spot far outside the main view.
const FAR: Vec3 = Vec3::new(-30.0, 0.0, 0.0);

/// A camera so close to a unit sphere at `center` that the sphere fills its whole view.
fn close_up(center: Vec3) -> Camera {
    PerspectiveCamera::new(0.6, 1.0, 0.05, 20.0)
        .look_at(center + Vec3::new(0.0, 0.0, 1.3), center)
        .into_camera()
}

/// A floor-sized screen at the origin whose emission is the texture `map`.
fn screen(map: relic_core::TextureId) -> Mesh {
    Mesh::new(
        PlaneGeometry::new(3.0, 3.0),
        StandardMaterial::emissive([1.0, 1.0, 1.0], 1.0)
            .with_rim(0.0)
            .with_emissive_map(map),
    )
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

#[test]
fn render_target_shows_another_camera_of_the_same_scene() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    // The red sphere sits far outside the main view; only the target's camera sees it.
    let far = Vec3::new(-30.0, 0.0, 0.0);
    let mut scene = dark_scene();
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 24), glow(RED)).with_position(far));
    let target = scene.add_render_target(RenderTarget::new(128, 128, close_up(far)));
    scene.add_mesh(screen(target.texture()));

    let frame = rig.render(&scene, &cam);
    assert_mostly(
        frame.at(&cam, Vec3::ZERO, 3),
        0,
        "screen showing the target",
    );
    assert_eq!(rig.renderer.stats().offscreen_views, 1);

    // The direct, composer-less path draws it too.
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let frame = render_direct(&gpu, &mut renderer, &scene, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "screen, direct render");
}

#[test]
fn an_oversized_target_is_clamped_to_what_the_device_allows() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let mut scene = dark_scene().with_background(0xff0000);
    let away = PerspectiveCamera::new(0.6, 1.0, 0.1, 10.0)
        .look_at(Vec3::new(0.0, 50.0, 0.0), Vec3::new(0.0, 50.0, -1.0))
        .into_camera();
    let target = scene.add_render_target(RenderTarget::new(u32::MAX, 0, away));
    scene.add_mesh(screen(target.texture()));

    for _ in 0..2 {
        let frame = rig.render(&scene, &cam);
        assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "clamped target");
    }
    assert_eq!(rig.renderer.offscreen_view_count(), 1);
}

#[test]
fn render_target_can_draw_a_scene_of_its_own() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let mut inner = dark_scene();
    inner.add_mesh(Mesh::new(SphereGeometry::new(1.0, 24), glow(GREEN)));
    // The inner scene shows a target of its own, which exercises the nesting guard.
    let nested = inner.add_render_target(RenderTarget::new(32, 32, close_up(Vec3::ZERO)));
    inner.add_mesh(screen(nested.texture()).with_position(Vec3::new(0.0, -5.0, 0.0)));

    let mut scene = dark_scene();
    let target = scene.add_render_target(
        RenderTarget::new(128, 96, close_up(Vec3::ZERO)).with_scene(Arc::new(inner)),
    );
    scene.add_mesh(screen(target.texture()));

    let frame = rig.render(&scene, &cam);
    assert_mostly(
        frame.at(&cam, Vec3::ZERO, 3),
        1,
        "screen showing the inner scene",
    );
}

#[test]
fn render_target_viewing_its_own_screen_does_not_feed_back() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let mut scene = dark_scene().with_background(0x0000ff);
    // The target's camera is the main camera: it looks straight at the screen that shows it.
    let target = scene.add_render_target(RenderTarget::new(128, 96, cam));
    scene.add_mesh(screen(target.texture()));

    for _ in 0..3 {
        let frame = rig.render(&scene, &cam);
        // Outside the screen the main view is the plain blue backdrop.
        assert_mostly(frame.px(4, 4), 2, "backdrop");
        // The picture holds the screen again, and there it is switched off rather than a
        // picture of itself.
        let inner = frame.at(&cam, Vec3::ZERO, 1);
        assert!(
            inner.iter().all(|c| *c < 40.0),
            "screen inside its own picture is dark: {inner:?}"
        );
    }
}

#[test]
fn a_once_target_keeps_its_image_until_refresh_is_requested() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    // The target looks at empty space, so its image is the scene backdrop.
    let away = PerspectiveCamera::new(0.6, 1.0, 0.1, 10.0)
        .look_at(Vec3::new(0.0, 50.0, 0.0), Vec3::new(0.0, 50.0, -1.0))
        .into_camera();
    let mut scene = dark_scene().with_background(0xff0000);
    let target =
        scene.add_render_target(RenderTarget::new(64, 64, away).with_refresh(RefreshPolicy::Once));
    scene.add_mesh(screen(target.texture()));

    let frame = rig.render(&scene, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "first draw");
    assert_eq!(rig.renderer.stats().offscreen_views, 1);

    scene = scene.with_background(0x0000ff);
    let frame = rig.render(&scene, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "frozen image");
    assert_eq!(
        rig.renderer.stats().offscreen_views,
        0,
        "a baked target is not redrawn"
    );

    if let Some(t) = scene.render_target_mut(target) {
        t.request_refresh();
    }
    let frame = rig.render(&scene, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 2, "refreshed image");
}

#[test]
fn an_interval_target_redraws_on_its_period() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let mut scene = dark_scene();
    let target = scene.add_render_target(
        RenderTarget::new(64, 64, close_up(Vec3::ZERO)).with_refresh(RefreshPolicy::Interval(3)),
    );
    scene.add_mesh(screen(target.texture()));

    let drawn: Vec<u32> = (0..7)
        .map(|_| {
            rig.render(&scene, &cam);
            rig.renderer.stats().offscreen_views
        })
        .collect();
    assert_eq!(drawn, [1, 0, 0, 1, 0, 0, 1]);
}

#[test]
fn an_interval_target_with_animated_camera_still_honors_its_period() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let red_at = Vec3::new(-12.0, 0.0, 0.0);
    let blue_at = Vec3::new(12.0, 0.0, 0.0);
    let mut scene = dark_scene();
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 24), glow(RED)).with_position(red_at));
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 24), glow(BLUE)).with_position(blue_at));
    let target = scene.add_render_target(
        RenderTarget::new(64, 64, close_up(red_at)).with_refresh(RefreshPolicy::Interval(3)),
    );
    scene.add_mesh(screen(target.texture()));

    let mut drawn = Vec::with_capacity(7);
    for step in 0..7 {
        let focus = if step == 0 {
            red_at
        } else {
            blue_at + Vec3::Y * (step as f32 * 0.01)
        };
        if let Some(t) = scene.render_target_mut(target) {
            t.camera = close_up(focus);
        }
        let frame = rig.render(&scene, &cam);
        drawn.push(rig.renderer.stats().offscreen_views);
        let expected_channel = if step < 3 { 0 } else { 2 };
        assert_mostly(
            frame.at(&cam, Vec3::ZERO, 3),
            expected_channel,
            if step < 3 {
                "cached red frame before interval elapses"
            } else {
                "updated blue frame once interval elapses"
            },
        );
    }
    assert_eq!(drawn, [1, 0, 0, 1, 0, 0, 1]);
}

#[test]
fn a_render_target_projects_cleanly_as_a_spotlight_gobo() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 4.0, 0.01), Vec3::ZERO)
        .into_camera();

    let mut sub = dark_scene().with_background(0x00ff00);
    sub.add_mesh(Mesh::new(SphereGeometry::new(0.35, 24), glow(RED)));
    let sub_cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 10.0)
        .look_at(Vec3::new(0.0, 0.0, 2.0), Vec3::ZERO)
        .into_camera();

    let mut scene = dark_scene();
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    let gobo = scene.add_render_target(
        RenderTarget::new(64, 64, sub_cam)
            .with_scene(Arc::new(sub))
            .with_refresh(RefreshPolicy::Interval(4)),
    );
    // Left half uses LeanPbr, right half uses CoatedSurface (clearcoat) so both 1-mip gobo WGSL
    // helpers (`SPOT_GOBO_WGSL` and `LIGHTING_EXT_WGSL`) execute on the GPU.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(3.0, 6.0),
            StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.9).with_rim(0.0),
        )
        .with_position(Vec3::new(-1.5, 0.0, 0.0)),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(3.0, 6.0),
            StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.9)
                .with_clearcoat(0.35, 0.2)
                .with_rim(0.0),
        )
        .with_position(Vec3::new(1.5, 0.0, 0.0)),
    );
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::NEG_Y,
            0xffffff,
            40.0,
            20.0,
            0.55,
        )
        .with_gobo(gobo.texture()),
    );

    // The ball's outline covers tan(asin(0.35 / 2.0)) / tan(0.4) = 0.42 of the gobo's half width,
    // and the cone lights the floor to 4 tan(0.55) = 2.45: the ball's image ends at 1.03, and the
    // full-brightness inner cone at 4 tan(0.72 * 0.55) = 1.67.
    let frame = rig.render(&scene, &cam);
    assert_mostly(
        frame.at(&cam, Vec3::new(-0.08, 0.0, 0.0), 1),
        0,
        "center red ball via LeanPbr 1-mip gobo",
    );
    assert_mostly(
        frame.at(&cam, Vec3::new(0.08, 0.0, 0.0), 1),
        0,
        "center red ball via CoatedSurface 1-mip gobo",
    );
    assert_mostly(
        frame.at(&cam, Vec3::new(-1.5, 0.0, 0.0), 2),
        1,
        "outer green backdrop via LeanPbr 1-mip gobo",
    );
    assert_mostly(
        frame.at(&cam, Vec3::new(1.5, 0.0, 0.0), 2),
        1,
        "outer green backdrop via CoatedSurface 1-mip gobo",
    );
}

/// A wide mirror on the ground with a glowing red ball above it and a green one hidden below.
fn mirror_scene(roughness: f32) -> Scene {
    let mut scene = dark_scene();
    scene.add_reflector(
        Reflector::new(10.0, 10.0)
            .with_reflectivity(1.0)
            .with_roughness(roughness),
    );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.5, 24), glow(RED)).with_position(Vec3::new(0.0, 1.0, 0.0)),
    );
    // Below the mirror plane, on the mirrored camera's line of sight to the red ball.
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.4, 24), glow(GREEN))
            .with_position(Vec3::new(0.0, -0.75, 2.5)),
    );
    scene
}

#[test]
fn mirror_reflects_what_is_above_it_and_clips_what_is_below() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let frame = rig.render(&mirror_scene(0.0), &cam);
    // The reflection of a point appears where its mirror image projects.
    let image = Vec3::new(0.0, -1.0, 0.0);
    assert_mostly(frame.at(&cam, image, 2), 0, "reflected ball");
    let empty = frame.at(&cam, Vec3::new(3.0, 0.0, 1.0), 2);
    assert!(
        empty.iter().all(|c| *c < 30.0),
        "empty mirror is dark: {empty:?}"
    );
    assert_eq!(rig.renderer.stats().offscreen_views, 1);
}

#[test]
fn mirror_reflects_the_sky_above_it_not_the_ground_below() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    // Green over the horizon, red under it.
    let (w, h) = (32, 16);
    let pixels = (0..w * h)
        .map(|i| if i / w < h / 2 { GREEN } else { RED })
        .collect();
    let mut scene = dark_scene().with_environment(EnvironmentConfig::new(
        EnvironmentMap::from_rgb_f32(w, h, pixels),
    ));
    scene.environment_intensity = 0.0;
    scene.add_reflector(Reflector::new(10.0, 10.0).with_reflectivity(1.0));

    let frame = rig.render(&scene, &cam);
    // The camera looks down at the mirror, so the rays it reflects go up.
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 1, "sky in the mirror");
    assert_mostly(
        frame.at(&cam, Vec3::new(2.0, 0.0, 1.5), 3),
        1,
        "sky, off-centre",
    );
}

#[test]
fn cascaded_shadows_fall_in_the_right_place_inside_a_reflection() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let toward_light = Vec3::new(0.0, 0.3, 1.0);
    let mut scene = dark_scene().with_directional_light(
        DirectionalLight::new(toward_light, 2.0)
            .with_cast_shadow(true)
            .with_csm(3, 30.0),
    );
    scene.add_reflector(Reflector::new(10.0, 10.0).with_reflectivity(1.0));
    let matte = StandardMaterial::dielectric_hex(0xffffff, 0.9).with_rim(0.0);
    // A wall behind a box: the light comes from the front, so the box shades the wall.
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(8.0, 3.0, 0.2), matte).with_position(Vec3::new(0.0, 1.5, -2.0)),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.8, 0.8, 0.8), matte).with_position(Vec3::new(0.0, 1.2, -1.0)),
    );

    let frame = rig.render(&scene, &cam);
    // Where the wall's shaded and lit spots appear mirrored in the floor.
    let shaded = luma(frame.at(&cam, Vec3::new(0.0, -0.93, -1.9), 1));
    let lit = luma(frame.at(&cam, Vec3::new(1.8, -0.93, -1.9), 1));
    assert!(lit > 80.0, "the reflected wall is lit ({lit})");
    assert!(
        shaded < lit * 0.4,
        "the reflected shadow is dark ({shaded} vs {lit})"
    );
}

#[test]
fn a_rough_mirror_blurs_its_reflection() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let sharp = rig.render(&mirror_scene(0.0), &cam);
    let rough = rig.render(&mirror_scene(0.9), &cam);
    // Just outside the reflected ball's silhouette.
    let beside = Vec3::new(0.72, -1.0, 0.0);
    let s = sharp.at(&cam, beside, 1)[0];
    let r = rough.at(&cam, beside, 1)[0];
    assert!(s < 20.0, "sharp reflection has a hard edge ({s})");
    assert!(
        r > s + 12.0,
        "rough reflection bleeds past the edge ({r} vs {s})"
    );
}

fn catcher_scene(catcher: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x8090a0)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 2.0).with_cast_shadow(true));
    scene.environment_intensity = 0.0;
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.2, 0.4, 1.2), glow(RED))
            .with_position(Vec3::new(0.0, 1.6, 0.0)),
    );
    if catcher {
        scene.add_mesh(Mesh::shadow_catcher(
            PlaneGeometry::new(8.0, 8.0),
            ShadowMaterial::new().with_opacity(0.8),
        ));
    }
    scene
}

#[test]
fn shadow_catcher_is_invisible_except_where_a_shadow_falls() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let bare = rig.render(&catcher_scene(false), &cam);
    let caught = rig.render(&catcher_scene(true), &cam);

    let lit = Vec3::new(2.5, 0.0, 1.0);
    let (a, b) = (bare.at(&cam, lit, 2), caught.at(&cam, lit, 2));
    for c in 0..3 {
        assert!(
            (a[c] - b[c]).abs() < 3.0,
            "lit catcher shows the backdrop unchanged: {a:?} vs {b:?}"
        );
    }

    let under = Vec3::ZERO;
    let (a, b) = (bare.at(&cam, under, 2), caught.at(&cam, under, 2));
    for c in 0..3 {
        assert!(
            b[c] < a[c] * 0.6,
            "the box's shadow darkens the backdrop: {a:?} vs {b:?}"
        );
    }
}

fn probe_scene() -> (Scene, relic_core::CubeCameraId) {
    let mut scene = dark_scene();
    scene.environment_intensity = 1.0;
    let probe = scene.add_cube_camera(CubeCamera::new(Vec3::ZERO).with_resolution(64));
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.0, 48),
            StandardMaterial::new([1.0, 1.0, 1.0], 1.0, 0.05).with_rim(0.0),
        )
        .with_env_probe(probe),
    );
    let wall = |size: Vec3, at: Vec3, color| {
        Mesh::new(BoxGeometry::new(size.x, size.y, size.z), glow(color)).with_position(at)
    };
    scene.add_mesh(wall(
        Vec3::new(0.2, 9.0, 9.0),
        Vec3::new(4.5, 0.0, 0.0),
        RED,
    ));
    scene.add_mesh(wall(
        Vec3::new(0.2, 9.0, 9.0),
        Vec3::new(-4.5, 0.0, 0.0),
        BLUE,
    ));
    scene.add_mesh(wall(
        Vec3::new(9.0, 0.2, 9.0),
        Vec3::new(0.0, 4.5, 0.0),
        GREEN,
    ));
    (scene, probe)
}

#[test]
fn cube_camera_probe_reflects_its_surroundings_in_the_right_directions() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();
    let (mut scene, probe) = probe_scene();

    let frame = rig.render(&scene, &cam);
    assert_eq!(
        rig.renderer.stats().offscreen_views,
        6,
        "one view per cube face"
    );
    // A surface point whose normal is 45° off the view axis mirrors the wall on that side.
    let d = std::f32::consts::FRAC_1_SQRT_2;
    assert_mostly(frame.at(&cam, Vec3::new(d, 0.0, d), 2), 0, "+X side");
    assert_mostly(frame.at(&cam, Vec3::new(-d, 0.0, d), 2), 2, "-X side");
    assert_mostly(frame.at(&cam, Vec3::new(0.0, d, d), 2), 1, "+Y side");

    // A baked probe costs nothing on later frames, and keeps its image.
    let frame = rig.render(&scene, &cam);
    assert_eq!(rig.renderer.stats().offscreen_views, 0);
    assert_mostly(frame.at(&cam, Vec3::new(d, 0.0, d), 2), 0, "+X side, baked");

    if let Some(p) = scene.cube_camera_mut(probe) {
        p.request_refresh();
    }
    rig.render(&scene, &cam);
    assert_eq!(rig.renderer.stats().offscreen_views, 6, "refresh re-bakes");
}

#[test]
fn a_probe_lit_mesh_follows_a_change_of_geometry() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO)
        .into_camera();

    let mut scene = dark_scene();
    let probe = scene.add_cube_camera(
        CubeCamera::new(Vec3::ZERO)
            .with_resolution(16)
            .with_refresh(RefreshPolicy::EveryFrame),
    );
    let node =
        scene.add_mesh(Mesh::new(BoxGeometry::new(1.6, 1.6, 1.6), glow(RED)).with_env_probe(probe));
    // Inside the box's silhouette, outside the sphere's.
    let corner = Vec3::new(0.7, 0.7, 0.8);

    for _ in 0..2 {
        let frame = rig.render(&scene, &cam);
        assert_mostly(frame.at(&cam, corner, 1), 0, "box corner");
    }

    if let Some(mut mesh) = scene.node_mut_by_id(node) {
        mesh.set_geometry(SphereGeometry::new(1.0, 32));
    }
    let frame = rig.render(&scene, &cam);
    // A sphere is wider than the old box along the axes and narrower on the diagonal.
    assert_mostly(
        frame.at(&cam, Vec3::new(0.9, 0.0, 0.0), 1),
        0,
        "sphere side",
    );
    let p = frame.at(&cam, Vec3::new(0.85, 0.85, 0.0), 1);
    assert!(p[0] < 30.0, "the sphere leaves the corner empty: {p:?}");
}

/// A `Once` target that looks at empty space, so it holds the backdrop color of `background`,
/// on a screen at the origin.
fn backdrop_screen_scene(background: u32) -> Scene {
    let away = PerspectiveCamera::new(0.6, 1.0, 0.1, 10.0)
        .look_at(Vec3::new(0.0, 50.0, 0.0), Vec3::new(0.0, 50.0, -1.0))
        .into_camera();
    let mut scene = dark_scene().with_background(background);
    let target =
        scene.add_render_target(RenderTarget::new(64, 64, away).with_refresh(RefreshPolicy::Once));
    scene.add_mesh(screen(target.texture()));
    scene
}

#[test]
fn two_scenes_drawn_by_one_renderer_keep_their_own_captures() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    // The same target index, size, camera and policy in both scenes.
    let red = backdrop_screen_scene(0xff0000);
    let blue = backdrop_screen_scene(0x0000ff);

    let frame = rig.render(&red, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "first scene");
    let frame = rig.render(&blue, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 2, "second scene");
    assert_eq!(rig.renderer.stats().offscreen_views, 1, "its own capture");

    let frame = rig.render(&red, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "back to the first");
    assert_eq!(rig.renderer.stats().offscreen_views, 0, "still baked");
    assert_eq!(rig.renderer.offscreen_view_count(), 2);
}

#[test]
fn a_target_can_show_a_target_registered_after_it() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let mut scene = dark_scene();
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 24), glow(RED)).with_position(FAR));
    // The first target films a screen that shows the second, which films the red ball.
    let aside = Vec3::new(30.0, 0.0, 0.0);
    let filming = PerspectiveCamera::new(0.6, 1.0, 0.05, 20.0)
        .look_at(aside + Vec3::new(0.0, 1.2, 0.6), aside)
        .into_camera();
    let first = scene.add_render_target(RenderTarget::new(64, 64, filming));
    let second = scene.add_render_target(RenderTarget::new(64, 64, close_up(FAR)));
    scene.add_mesh(screen(second.texture()).with_position(aside));
    scene.add_mesh(screen(first.texture()));

    // The first target sees the second as it was drawn the frame before.
    rig.render(&scene, &cam);
    let frame = rig.render(&scene, &cam);
    assert_mostly(frame.at(&cam, Vec3::ZERO, 3), 0, "a picture of a picture");
}

#[test]
fn removed_views_release_their_targets_at_once() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let mut scene = dark_scene();
    let probe = scene.add_cube_camera(CubeCamera::new(Vec3::ZERO).with_resolution(16));
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.5, 24), glow(GREEN))
            .with_position(Vec3::new(2.0, 0.5, 0.0))
            .with_env_probe(probe),
    );
    let target = scene.add_render_target(RenderTarget::new(64, 64, close_up(FAR)));
    scene.add_mesh(screen(target.texture()));
    rig.render(&scene, &cam);
    assert_eq!(rig.renderer.offscreen_view_count(), 2);

    assert!(scene.remove_render_target(target).is_some());
    assert!(scene.remove_cube_camera(probe).is_some());
    let frame = rig.render(&scene, &cam);
    assert_eq!(rig.renderer.offscreen_view_count(), 0);
    assert_eq!(rig.renderer.stats().offscreen_views, 0);
    // The screen is switched off, and the mesh that was probe-lit still draws.
    let off = frame.at(&cam, Vec3::ZERO, 3);
    assert!(
        off.iter().all(|c| *c < 30.0),
        "screen without its target: {off:?}"
    );
    assert_mostly(
        frame.at(&cam, Vec3::new(2.0, 0.5, 0.0), 1),
        1,
        "unprobed mesh",
    );
}

#[test]
fn prepare_and_draw_into_a_pass_of_your_own_shows_offscreen_views() {
    let Some(gpu) = gpu() else { return };
    let cam = camera();

    let mut scene = mirror_scene(0.0);
    scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 24), glow(BLUE)).with_position(FAR));
    let target = scene.add_render_target(RenderTarget::new(64, 64, close_up(FAR)));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.0, 1.0, 0.1),
            StandardMaterial::emissive([1.0, 1.0, 1.0], 1.0)
                .with_rim(0.0)
                .with_emissive_map(target.texture()),
        )
        .with_position(Vec3::new(2.5, 1.0, 0.0)),
    );

    let output = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    renderer.set_viewport_size(W, H);
    renderer.prepare(&gpu.device, &gpu.queue, &scene, &cam);
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    renderer.encode_shadows(&mut encoder);
    {
        let mut pass = output.begin(&mut encoder, wgpu::Color::BLACK);
        renderer.draw(&mut pass);
    }
    gpu.queue.submit([encoder.finish()]);
    let frame = Frame {
        rgba: output.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
    };

    assert_mostly(frame.at(&cam, Vec3::new(0.0, -1.0, 0.0), 2), 0, "mirror");
    assert_mostly(frame.at(&cam, Vec3::new(2.5, 1.0, 0.06), 2), 2, "target");
    assert_eq!(renderer.stats().offscreen_views, 2);
}

#[test]
fn cube_camera_probe_tells_down_front_and_back_apart() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    let mut scene = dark_scene();
    scene.environment_intensity = 1.0;
    let probe = scene.add_cube_camera(CubeCamera::new(Vec3::ZERO).with_resolution(64));
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.0, 48),
            StandardMaterial::new([1.0, 1.0, 1.0], 1.0, 0.05).with_rim(0.0),
        )
        .with_env_probe(probe),
    );
    let wall = |size: Vec3, at: Vec3, color| {
        Mesh::new(BoxGeometry::new(size.x, size.y, size.z), glow(color)).with_position(at)
    };
    scene.add_mesh(wall(
        Vec3::new(9.0, 0.2, 9.0),
        Vec3::new(0.0, -4.5, 0.0),
        GREEN,
    ));
    // Behind the camera, and behind the ball.
    scene.add_mesh(wall(
        Vec3::new(20.0, 9.0, 0.2),
        Vec3::new(0.0, 0.0, 4.5),
        RED,
    ));
    scene.add_mesh(wall(
        Vec3::new(20.0, 9.0, 0.2),
        Vec3::new(0.0, 0.0, -4.5),
        BLUE,
    ));

    let frame = rig.render(&scene, &cam);
    let d = std::f32::consts::FRAC_1_SQRT_2;
    assert_mostly(frame.at(&cam, Vec3::new(0.0, -d, d), 2), 1, "-Y below");
    assert_mostly(
        frame.at(&cam, Vec3::new(0.0, 0.0, 1.0), 2),
        0,
        "+Z behind the camera",
    );
    // Near the silhouette the ball mirrors what is behind it.
    let (sin, cos) = 65.0_f32.to_radians().sin_cos();
    assert_mostly(
        frame.at(&cam, Vec3::new(sin, 0.0, cos), 1),
        2,
        "-Z behind the ball",
    );
}

#[test]
fn a_probe_handle_from_another_scene_binds_a_mesh_to_nothing() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    // A handle with the same index as this scene's probe, but from another scene.
    let foreign = Scene::new().add_cube_camera(CubeCamera::new(Vec3::ZERO));
    let mut scene = dark_scene();
    scene.environment_intensity = 1.0;
    let probe = scene.add_cube_camera(CubeCamera::new(Vec3::ZERO).with_resolution(64));
    assert_eq!(foreign.index(), probe.index());
    assert!(scene.cube_camera(foreign).is_none());
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.0, 48),
            StandardMaterial::new([1.0, 1.0, 1.0], 1.0, 0.05).with_rim(0.0),
        )
        .with_env_probe(probe),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.2, 9.0, 9.0), glow(RED))
            .with_position(Vec3::new(4.5, 0.0, 0.0))
            .with_env_probe(foreign),
    );

    // The wall is not this probe's mesh, so the probe captures it and the ball mirrors it.
    let frame = rig.render(&scene, &cam);
    let d = std::f32::consts::FRAC_1_SQRT_2;
    assert_mostly(
        frame.at(&cam, Vec3::new(d, 0.0, d), 2),
        0,
        "wall in the ball",
    );
}

#[test]
fn idle_offscreen_views_release_their_targets() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu);
    let cam = camera();

    let (mut scene, _) = probe_scene();
    scene.add_reflector(Reflector::new(4.0, 4.0).with_position(Vec3::new(0.0, -2.0, 0.0)));
    let target = scene.add_render_target(RenderTarget::new(64, 64, close_up(Vec3::ZERO)));
    scene.add_mesh(screen(target.texture()).with_position(Vec3::new(0.0, -1.5, 0.0)));
    rig.render(&scene, &cam);
    assert_eq!(rig.renderer.offscreen_view_count(), 3);

    let empty = dark_scene();
    for _ in 0..260 {
        rig.render(&empty, &cam);
    }
    assert_eq!(rig.renderer.offscreen_view_count(), 0);
    assert_eq!(rig.renderer.stats().offscreen_views, 0);
}
