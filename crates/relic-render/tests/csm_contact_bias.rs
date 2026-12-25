//! GPU tests for the receiver bias of cascaded sun shadows: a shadow starts where its caster
//! touches the ground, and a surface that nothing covers never shadows itself.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Mesh, PerspectiveCamera, Scene,
    StandardMaterial,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const W: u32 = 640;
const H: u32 = 360;

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn grey() -> StandardMaterial {
    StandardMaterial::dielectric_hex(0x9a9a9a, 0.9).with_rim(0.0)
}

/// Level ground whose top is at `y = 0`, lit by one sun towards `sun`.
fn yard(sun: Vec3, shadows: bool) -> Scene {
    let sun = DirectionalLight::new(sun, 2.0);
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.15))
        .with_directional_light(if shadows {
            sun.with_cast_shadow(true).with_csm(3, 45.0)
        } else {
            sun
        });
    scene.environment_intensity = 0.0;
    scene
}

fn ground(tilt: Quat) -> Mesh {
    Mesh::new(BoxGeometry::new(120.0, 0.2, 120.0), grey())
        .with_position(tilt * Vec3::new(0.0, -0.1, 0.0))
        .with_rotation(tilt)
}

fn camera(eye: Vec3, target: Vec3) -> Camera {
    PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 200.0)
        .look_at(eye, target)
        .into_camera()
}

fn render(gpu: &GpuContext, scene: &Scene, camera: &Camera) -> Vec<u8> {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::single_sample());
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::single_sample());
    renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

/// Green channel at the projection of the world point `point`.
fn green_at(rgba: &[u8], camera: &Camera, point: Vec3) -> f32 {
    let [x, y] = camera
        .project_to_screen(point, W as f32, H as f32)
        .expect("point projects on screen");
    let (x, y) = (x as u32, y as u32);
    assert!(x < W && y < H, "{point} is outside the picture");
    f32::from(rgba[((y * W + x) * 4 + 1) as usize])
}

/// World size of a texel of the first cascade in these scenes: a slice of about 5.5 units radius
/// on a 2048-pixel tile.
const NEAR_TEXEL: f32 = 2.0 * 5.5 / 2048.0;

/// Sun at 45 degrees shining towards `+X`.
const SLANTED: Vec3 = Vec3::new(-1.0, 1.0, 0.0);

/// Before: the bias spanned 12 to 30 cm along the sun ray, more than the slab is thick.
#[test]
fn a_thin_slab_casts_a_shadow() {
    let Some(gpu) = gpu() else { return };
    let mut scene = yard(SLANTED, true);
    scene.add(ground(Quat::IDENTITY));
    scene.add(Mesh::new(BoxGeometry::new(0.5, 0.05, 0.5), grey()).with_xyz(0.0, 0.025, 0.0));
    let camera = camera(Vec3::new(0.7, 0.7, 0.9), Vec3::new(0.2, 0.0, 0.0));
    let rgba = render(&gpu, &scene, &camera);
    let open = green_at(&rgba, &camera, Vec3::new(0.45, 0.0, 0.0));
    let shadow = green_at(&rgba, &camera, Vec3::new(0.27, 0.0, 0.0));
    assert!(shadow < 0.6 * open, "shadow {shadow} on ground {open}");
}

#[test]
fn a_box_shadow_starts_at_its_base() {
    let Some(gpu) = gpu() else { return };
    for sun in [
        SLANTED,
        Vec3::new(-1.0, 0.5, 0.0),
        Vec3::new(-1.0, 0.7, 0.7),
    ] {
        let mut scene = yard(sun, true);
        scene.add(ground(Quat::IDENTITY));
        scene.add(Mesh::new(BoxGeometry::new(1.0, 1.0, 1.0), grey()).with_xyz(0.0, 0.5, 0.0));
        // Close enough that a shadow texel spans several pixels.
        let corner = Vec3::new(0.5, 0.0, 0.42);
        let camera = camera(Vec3::new(0.75, 0.45, 0.75), corner);
        let rgba = render(&gpu, &scene, &camera);
        let open = green_at(&rgba, &camera, Vec3::new(0.5, 0.0, 0.62));
        let gap = (1..200)
            .map(|i| i as f32 * 0.001)
            .find(|d| green_at(&rgba, &camera, corner + Vec3::X * *d) < 0.6 * open)
            .expect("the box casts a shadow");
        let texels = gap / NEAR_TEXEL;
        println!("sun {sun}: first shadow after {gap} units, {texels} texels");
        assert!(
            texels <= 3.0,
            "sun {sun}: the shadow starts {texels} texels off"
        );
    }
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum();
    10.0 * (255.0_f64.powi(2) * a.len() as f64 / sum.max(1e-9)).log10()
}

/// The view reaches from two units to past the last cascade.
#[test]
fn open_ground_never_shadows_itself() {
    let Some(gpu) = gpu() else { return };
    let mut worst = f64::MAX;
    for tilt in [
        Quat::IDENTITY,
        Quat::from_rotation_x(0.2),
        Quat::from_rotation_z(0.35),
        Quat::from_rotation_z(-0.3) * Quat::from_rotation_x(-0.15),
    ] {
        for elevation in [10.0_f32, 30.0, 60.0, 90.0] {
            for azimuth in [0.3_f32, 2.2, 4.0] {
                let (sin, cos) = elevation.to_radians().sin_cos();
                let sun = Vec3::new(cos * azimuth.cos(), sin, cos * azimuth.sin());
                let up = tilt * Vec3::Y;
                let eye = tilt * Vec3::new(0.0, 2.0, 0.0);
                let camera = camera(eye, eye + tilt * Vec3::new(0.0, -0.33, -1.0));
                let [plain, shadowed] = [false, true].map(|shadows| {
                    let mut scene = yard(sun, shadows);
                    scene.add(ground(tilt));
                    render(&gpu, &scene, &camera)
                });
                let psnr = psnr(&plain, &shadowed);
                worst = worst.min(psnr);
                let facing = up.dot(sun.normalize());
                assert!(
                    facing <= 0.0 || psnr > 55.0,
                    "tilt {tilt}, sun at {elevation} degrees (cosine {facing}): {psnr} dB"
                );
            }
        }
    }
    println!("worst: {worst} dB");
}
