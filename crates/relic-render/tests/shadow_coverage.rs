//! GPU tests for receivers a directional light's shadow box does not cover: one beyond the box's
//! far side is still shadowed by the casters the box recorded above it, so a box sized for the
//! upper floors of a building cannot let the sun through onto the ground floor, while open ground
//! beyond the box and ground beside it stay lit. Light shafts march the haze by the same rule.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Vec3, Vec4Swizzles};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, OrthographicCamera,
    PerspectiveCamera, PlaneGeometry, Scene, StandardMaterial,
};
use relic_render::{
    EffectComposer, GpuContext, LightShaftConfig, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats, directional_shadow_matrix,
};

const W: u32 = 160;
const H: u32 = 120;

/// A shadow extent that covers a tower's upper floors but not its ground floor.
const SMALL_EXTENT: f32 = 4.0;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// How a scene's sun casts shadows.
#[derive(Clone, Copy, Debug)]
enum Sun {
    /// No shadows at all: what full sun looks like.
    Unshadowed,
    /// A box fitted around every caster.
    FittedBox,
    /// A box of this half-extent around the casters' centre.
    Box(f32),
}

impl Sun {
    fn light(self, direction: Vec3) -> DirectionalLight {
        let light = DirectionalLight::new(direction, 2.0);
        match self {
            Self::Unshadowed => light,
            Self::FittedBox => light.with_cast_shadow(true),
            Self::Box(extent) => light.with_cast_shadow(true).with_shadow_extent(extent),
        }
    }
}

fn base_scene(sun: DirectionalLight) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.15))
        .with_directional_light(sun);
    scene.environment_intensity = 0.0;
    scene
}

fn grey() -> StandardMaterial {
    StandardMaterial::dielectric_hex(0x9a9a9a, 0.9).with_rim(0.0)
}

/// Light-space position of `point` in the box `Sun::Box(extent)` builds around `center`: `x`
/// and `y` in `-1..=1` inside the box, `z` beyond `1` past its far side.
fn light_ndc(direction: Vec3, center: Vec3, extent: f32, point: Vec3) -> Vec3 {
    let clip = directional_shadow_matrix(direction, center, extent) * point.extend(1.0);
    clip.xyz() / clip.w
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Mean luma over the 5x5 pixels around the projection of the world point `point`.
fn luma_at(rgba: &[u8], camera: &Camera, point: Vec3) -> f32 {
    let [sx, sy] = camera
        .project_to_screen(point, W as f32, H as f32)
        .expect("point projects on screen");
    let (cx, cy) = (sx as i32, sy as i32);
    let mut sum = 0.0;
    for y in cy - 2..=cy + 2 {
        for x in cx - 2..=cx + 2 {
            let i = ((y.clamp(0, H as i32 - 1) as u32 * W + x.clamp(0, W as i32 - 1) as u32) * 4)
                as usize;
            sum += luma([
                f32::from(rgba[i]),
                f32::from(rgba[i + 1]),
                f32::from(rgba[i + 2]),
            ]);
        }
    }
    sum / 25.0
}

fn render(gpu: &GpuContext, scene: &Scene, camera: &Camera) -> Vec<u8> {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

// --- A closed ground-floor room under a tall tower --------------------------------------------

const TOWER_SUN: Vec3 = Vec3::new(0.2, 1.0, 0.1);
/// Centre of the tower's casters (the floor plane is not one), which the shadow box centres on.
const TOWER_CENTER: Vec3 = Vec3::new(0.0, 10.15, 0.0);
const ROOM_FLOOR: [Vec3; 2] = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, -1.2)];

/// A six-by-six room closed on every side: twenty-metre walls, a ceiling slab three metres up,
/// and a roof on top. The camera stands inside on the ground floor.
fn tower(sun: Sun) -> Scene {
    let mut scene = base_scene(sun.light(TOWER_SUN));
    scene.add(Mesh::new(PlaneGeometry::new(12.0, 12.0), grey()));
    for x in [-3.15, 3.15] {
        scene.add(Mesh::new(BoxGeometry::new(0.3, 20.0, 6.6), grey()).with_xyz(x, 10.0, 0.0));
    }
    for z in [-3.15, 3.15] {
        scene.add(Mesh::new(BoxGeometry::new(6.0, 20.0, 0.3), grey()).with_xyz(0.0, 10.0, z));
    }
    scene.add(Mesh::new(BoxGeometry::new(6.0, 0.3, 6.0), grey()).with_xyz(0.0, 3.15, 0.0));
    scene.add(Mesh::new(BoxGeometry::new(6.6, 0.3, 6.6), grey()).with_xyz(0.0, 20.15, 0.0));
    scene
}

fn room_camera() -> Camera {
    PerspectiveCamera::new(1.1, W as f32 / H as f32, 0.05, 40.0)
        .look_at(Vec3::new(0.0, 2.2, 2.6), Vec3::new(-0.3, 0.0, -0.6))
        .into_camera()
}

/// Before: the ceiling slab is in the shadow map, the floor below it lies past the box's far
/// side, and the floor came out in full sun inside a closed room.
#[test]
fn a_floor_past_the_shadow_box_far_side_stays_under_the_ceiling_above_it() {
    for point in ROOM_FLOOR {
        let ndc = light_ndc(TOWER_SUN, TOWER_CENTER, SMALL_EXTENT, point);
        assert!(
            ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0 && ndc.z > 1.0,
            "the floor at {point} must lie past the far side of the box, inside it sideways: {ndc}"
        );
    }
    let ceiling = light_ndc(
        TOWER_SUN,
        TOWER_CENTER,
        SMALL_EXTENT,
        Vec3::new(0.0, 3.3, 0.0),
    );
    assert!(
        (0.0..1.0).contains(&ceiling.z),
        "the ceiling slab must be in the box: {ceiling}"
    );

    let Some(gpu) = gpu() else { return };
    let camera = room_camera();
    let sunlit = render(&gpu, &tower(Sun::Unshadowed), &camera);
    let fitted = render(&gpu, &tower(Sun::FittedBox), &camera);
    let small = render(&gpu, &tower(Sun::Box(SMALL_EXTENT)), &camera);
    for point in ROOM_FLOOR {
        let sunlit = luma_at(&sunlit, &camera, point);
        let fitted = luma_at(&fitted, &camera, point);
        let small = luma_at(&small, &camera, point);
        assert!(
            sunlit > fitted + 60.0,
            "the sun must light the floor at {point} when nothing casts shadows: \
             sunlit={sunlit:.1}, shadowed={fitted:.1}"
        );
        assert!(
            (small - fitted).abs() < 6.0,
            "a box that misses the floor at {point} in depth must shade it like a box that \
             covers it: small box={small:.1}, fitted box={fitted:.1}, full sun={sunlit:.1}"
        );
    }
}

// --- Open ground around a tall pole ------------------------------------------------------------

const POLE_SUN: Vec3 = Vec3::new(0.5, 1.0, 0.0);
const POLE_CENTER: Vec3 = Vec3::new(0.0, 6.0, 0.0);
const POLE_EXTENT: f32 = 2.5;
/// Ground in the pole's shadow, past the box's far side.
const UNDER_POLE: Vec3 = Vec3::new(-1.5, 0.0, 0.0);
/// Open ground past the box's far side, with nothing above it.
const OPEN_BEYOND: Vec3 = Vec3::new(-1.5, 0.0, 1.5);
/// Open ground beside the box, which the shadow map holds nothing about.
const BESIDE: Vec3 = Vec3::new(-1.5, 0.0, 4.0);

fn pole(sun: Sun) -> Scene {
    let mut scene = base_scene(sun.light(POLE_SUN));
    scene.add(Mesh::new(PlaneGeometry::new(40.0, 40.0), grey()));
    scene.add(Mesh::new(BoxGeometry::new(0.5, 12.0, 0.5), grey()).with_xyz(0.0, 6.0, 0.0));
    scene
}

fn ground_camera() -> Camera {
    OrthographicCamera::new(5.0, W as f32 / H as f32, 0.1, 40.0).look_at_with_up(
        Vec3::new(0.0, 20.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// Ground past the far side takes the shadows the box recorded above it and stays lit where
/// there are none; ground beside the box stays lit.
#[test]
fn open_ground_around_a_small_shadow_box_stays_lit() {
    let ndc = |point| light_ndc(POLE_SUN, POLE_CENTER, POLE_EXTENT, point);
    for point in [UNDER_POLE, OPEN_BEYOND] {
        let n = ndc(point);
        assert!(
            n.x.abs() < 1.0 && n.y.abs() < 1.0 && n.z > 1.0,
            "{point} must lie past the far side of the box, inside it sideways: {n}"
        );
    }
    let beside = ndc(BESIDE);
    assert!(
        beside.x.abs() > 1.0 || beside.y.abs() > 1.0,
        "{BESIDE} must lie beside the box: {beside}"
    );

    let Some(gpu) = gpu() else { return };
    let camera = ground_camera();
    let sunlit = render(&gpu, &pole(Sun::Unshadowed), &camera);
    let fitted = render(&gpu, &pole(Sun::FittedBox), &camera);
    let small = render(&gpu, &pole(Sun::Box(POLE_EXTENT)), &camera);
    let at = |frame: &[u8], point| luma_at(frame, &camera, point);

    assert!(
        at(&sunlit, UNDER_POLE) > at(&fitted, UNDER_POLE) + 60.0,
        "the pole must shade {UNDER_POLE} under a fitted box"
    );
    assert!(
        (at(&small, UNDER_POLE) - at(&fitted, UNDER_POLE)).abs() < 6.0,
        "the pole's shadow must reach {UNDER_POLE} past the small box's far side: small box={:.1}, \
         fitted box={:.1}, full sun={:.1}",
        at(&small, UNDER_POLE),
        at(&fitted, UNDER_POLE),
        at(&sunlit, UNDER_POLE)
    );
    for point in [OPEN_BEYOND, BESIDE] {
        assert!(
            (at(&small, point) - at(&sunlit, point)).abs() < 3.0,
            "open ground at {point} must stay in full sun: small box={:.1}, full sun={:.1}",
            at(&small, point),
            at(&sunlit, point)
        );
    }
}

// --- Haze under a roof ---------------------------------------------------------------------------

/// Height of the haze the camera looks through, under the roof.
const HAZE_Y: f32 = 1.0;
const HAZE_EXTENT: f32 = 4.5;
/// Centre of the roof and mast's bounds, which the shadow box centres on.
const HAZE_CENTER: Vec3 = Vec3::new(-0.05, 10.975, -0.05);

/// A six-by-six roof three metres up with a mast rising from it, over black ground. The mast
/// lifts the casters' centre so a box that holds the roof ends above the haze below it.
fn roof_with_mast(sun: Sun) -> Scene {
    let mut scene = base_scene(sun.light(Vec3::Y));
    scene.ambient_light = AmbientLight::new(0xffffff, 0.0);
    let black = StandardMaterial::new([0.0; 3], 0.0, 1.0).with_rim(0.0);
    scene.add(Mesh::new(PlaneGeometry::new(40.0, 40.0), black));
    scene.add(Mesh::new(BoxGeometry::new(6.0, 0.1, 6.0), black).with_xyz(0.0, 3.0, 0.0));
    scene.add(Mesh::new(BoxGeometry::new(0.2, 16.0, 0.2), black).with_xyz(2.8, 11.0, 2.8));
    scene
}

/// Before: the haze under the roof lies past the box's far side and glowed as if the roof were
/// not there.
#[test]
fn light_shafts_past_the_shadow_box_far_side_stay_under_the_roof() {
    let ndc = light_ndc(
        Vec3::Y,
        HAZE_CENTER,
        HAZE_EXTENT,
        Vec3::new(0.0, HAZE_Y, 0.0),
    );
    assert!(
        ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0 && ndc.z > 1.0,
        "the haze must lie past the far side of the box, inside it sideways: {ndc}"
    );
    let roof = light_ndc(Vec3::Y, HAZE_CENTER, HAZE_EXTENT, Vec3::new(0.0, 3.05, 0.0));
    assert!(
        (0.0..1.0).contains(&roof.z),
        "the roof must be in the box: {roof}"
    );

    let Some(gpu) = gpu() else { return };
    let camera = PerspectiveCamera::new(0.6, W as f32 / H as f32, 0.1, 60.0)
        .look_at(Vec3::new(0.0, HAZE_Y, 6.0), Vec3::new(0.0, HAZE_Y, 0.0))
        .into_camera();
    let probe = Vec3::new(0.0, HAZE_Y, 0.0);
    let output = OffscreenTarget::new(
        &gpu.device,
        W,
        H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let config = PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_light_shafts(
            LightShaftConfig::new()
                .with_intensity(1.0)
                .with_density(0.05)
                .with_max_distance(8.0),
        );
    let haze = |sun| {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut composer = EffectComposer::with_config(&gpu.device, W, H, 4, config);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &roof_with_mast(sun),
            &camera,
            &output,
        );
        let rgba = output.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        luma_at(&rgba, &camera, probe)
    };
    let fitted = haze(Sun::FittedBox);
    let small = haze(Sun::Box(HAZE_EXTENT));
    assert!(
        fitted > 2.0,
        "the haze between the camera and the roof must glow: {fitted:.1}"
    );
    assert!(
        (small - fitted).abs() < 3.0,
        "haze past the box's far side must stay under the roof like a box that covers it: \
         small box={small:.1}, fitted box={fitted:.1}"
    );
}
