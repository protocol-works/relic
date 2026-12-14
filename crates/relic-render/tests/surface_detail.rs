//! GPU tests for surface detail: a [`DetailMap`] changes a surface only where it applies and
//! nothing at neutral values, and [`Parallax`] hides a recessed floor behind the wall of a
//! height step by the expected distance.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    Camera, DETAIL_NEUTRAL, DetailMap, DirectionalLight, Mesh, OrthographicCamera, Parallax,
    PlaneGeometry, Scene, StandardMaterial, Texture2D, TextureFilter, TextureId, TextureWrap,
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
fn top_camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// Looks at the floor from the `+X` side, `degrees` away from straight down.
fn tilted_camera(degrees: f32) -> Camera {
    let (s, c) = degrees.to_radians().sin_cos();
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(6.0 * s, 6.0 * c, 0.0),
        Vec3::ZERO,
        Vec3::Y,
    )
}

fn scene() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 1.0, 0.2), 1.0))
}

/// A linear, nearest-filtered, clamped texture, so each texel covers a crisp part of the floor.
fn texture(scene: &mut Scene, width: u32, height: u32, rgba: Vec<u8>, srgb: bool) -> TextureId {
    scene.add_texture(
        Texture2D::from_rgba8(width, height, rgba)
            .with_srgb(srgb)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_generate_mipmaps(false),
    )
}

/// A packed detail texture of one texel.
fn detail_texture(scene: &mut Scene, texel: [u8; 4]) -> TextureId {
    texture(scene, 1, 1, texel.to_vec(), false)
}

fn render(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene, camera: &Camera) -> Vec<u8> {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

/// Renders a `2 × 2` floor of `material` from `camera`.
fn floor(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    scene: &mut Scene,
    material: StandardMaterial,
    camera: &Camera,
) -> Vec<u8> {
    let node = scene.add_mesh(Mesh::new(PlaneGeometry::new(2.0, 2.0), material));
    let frame = render(gpu, renderer, scene, camera);
    scene.remove_node(node);
    frame
}

/// Brightness (sum of the channels) of pixel `(x, y)`.
fn brightness(rgba: &[u8], x: u32, y: u32) -> u32 {
    let i = ((y.min(H - 1) * W + x.min(W - 1)) * 4) as usize;
    rgba[i..i + 3].iter().map(|c| u32::from(*c)).sum()
}

/// A textured, normal-mapped floor whose maps leave detail something to change.
fn textured(scene: &mut Scene) -> StandardMaterial {
    let albedo = texture(
        scene,
        2,
        2,
        [200, 150, 90, 255, 90, 120, 200, 255].repeat(2),
        true,
    );
    // Tilted normals and a height of full surface in the alpha.
    let normal = texture(
        scene,
        2,
        1,
        vec![200, 128, 230, 255, 60, 150, 230, 255],
        false,
    );
    StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.6)
        .with_rim(0.0)
        .with_map(albedo)
        .with_normal_map(normal)
}

#[test]
fn neutral_detail_and_unshifted_parallax_leave_the_floor_as_it_was() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene();
    let camera = tilted_camera(50.0);
    let base = textured(&mut scene);
    let plain = floor(&gpu, &mut renderer, &mut scene, base, &camera);
    assert!(plain.iter().any(|c| *c > 60), "the floor is lit");

    let n = DETAIL_NEUTRAL;
    let neutral = DetailMap::new(detail_texture(&mut scene, [n, n, n, 255]));
    for (what, material) in [
        ("a neutral detail map", base.with_detail_map(neutral)),
        // The height is all surface, so the march stops at once.
        (
            "parallax over a flat height",
            base.with_parallax(Parallax::new(0.2)),
        ),
        (
            "a neutral detail map and zero parallax",
            base.with_detail_map(neutral)
                .with_parallax(Parallax::new(0.0)),
        ),
    ] {
        assert!(material.has_surface_detail() || what.contains("zero"));
        let frame = floor(&gpu, &mut renderer, &mut scene, material, &camera);
        assert!(frame == plain, "{what} changed the floor");
    }
}

#[test]
fn detail_changes_the_floor_only_where_its_mask_lets_it() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene();
    let camera = top_camera();
    // The roughness map is plain white, but its alpha masks out the `u < 0.5` half.
    let mask = texture(
        &mut scene,
        2,
        1,
        vec![255, 255, 255, 0, 255, 255, 255, 255],
        false,
    );
    let base = StandardMaterial::new([0.8, 0.8, 0.8], 0.0, 0.6)
        .with_rim(0.0)
        .with_roughness_map(mask);
    let plain = floor(&gpu, &mut renderer, &mut scene, base, &camera);

    // A dark detail albedo with a tilted detail normal.
    let dark = DetailMap::new(detail_texture(&mut scene, [40, 200, 128, 255])).with_mask(true);
    let detailed = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_detail_map(dark),
        &camera,
    );

    let (masked, applied) = (W / 4, 3 * W / 4);
    for y in [H / 4, H / 2, 3 * H / 4] {
        assert_eq!(
            brightness(&detailed, masked, y),
            brightness(&plain, masked, y),
            "the masked half is untouched at row {y}"
        );
        let (before, after) = (
            brightness(&plain, applied, y),
            brightness(&detailed, applied, y),
        );
        assert!(
            after * 10 < before * 8,
            "the detail darkens the unmasked half at row {y}: {before} -> {after}"
        );
    }

    // Unmasked, the same detail darkens both halves alike.
    let unmasked = base.with_detail_map(dark.with_mask(false));
    let everywhere = floor(&gpu, &mut renderer, &mut scene, unmasked, &camera);
    let y = H / 2;
    let (left, right) = (
        brightness(&everywhere, masked, y),
        brightness(&everywhere, applied, y),
    );
    // Only the view direction differs across the floor.
    assert!(left.abs_diff(right) <= 3, "{left} {right}");
}

/// The first row from `start` down column `x` whose brightness is past halfway from `from` to
/// `to`.
fn edge_row(rgba: &[u8], x: u32, start: u32, from: u32, to: u32) -> f32 {
    let mid = (from + to) / 2;
    let rising = to > from;
    (start..H)
        .find(|&y| {
            let b = brightness(rgba, x, y);
            if rising { b > mid } else { b < mid }
        })
        .map_or(f32::NAN, |y| y as f32)
}

#[test]
fn parallax_shifts_a_recessed_floor_by_scale_times_tangent() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene();
    let degrees = 60.0_f32;
    let camera = tilted_camera(degrees);
    // Four texels along `u` (+X): a raised strip, then a floor recessed to the full depth whose
    // albedo turns from light to dark at `u = 0.5`. Seen from the +X side, each ray sinks
    // toward -X, so the floor's edge appears `scale * tan` repeats nearer the camera.
    let (l, d) = ([230, 230, 230, 255], [20, 20, 20, 255]);
    let albedo = texture(&mut scene, 4, 1, [l, l, d, d].concat(), true);
    let (top, deep) = ([128, 128, 255, 255], [128, 128, 255, 0]);
    let height = texture(&mut scene, 4, 1, [top, deep, deep, deep].concat(), false);
    let base = StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0)
        .with_rim(0.0)
        .with_map(albedo)
        .with_normal_map(height);
    let scale = 0.1;
    let parallax = Parallax::new(scale);

    let flat = floor(&gpu, &mut renderer, &mut scene, base, &camera);
    let shifted = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_parallax(parallax),
        &camera,
    );

    // Screen rows of the floor's edge and of the point `scale * tan` repeats nearer the camera
    // (one repeat spans the floor's 2 units along X).
    let project = |x: f32| {
        camera
            .project_to_screen(Vec3::new(x, 0.0, 0.0), W as f32, H as f32)
            .expect("on screen")
    };
    let [cx, edge_y] = project(0.0);
    let reach = scale * degrees.to_radians().tan() * 2.0;
    let [_, shifted_y] = project(reach);
    let column = cx as u32;
    // The far, light half is drawn above the near, dark one.
    let [_, far_y] = project(-0.2);
    let [_, near_y] = project(0.9);
    assert!(far_y < near_y);
    let (light, dark) = (
        brightness(&flat, column, far_y as u32),
        brightness(&flat, column, near_y as u32),
    );
    assert!(light > dark + 200, "the halves differ: {light} {dark}");

    let flat_edge = edge_row(&flat, column, far_y as u32, light, dark);
    let shifted_edge = edge_row(&shifted, column, far_y as u32, light, dark);
    assert!(
        (flat_edge - edge_y).abs() <= 1.5,
        "flat edge {flat_edge} at {edge_y}"
    );
    assert!(
        (shifted_edge - shifted_y).abs() <= 1.5,
        "the floor's edge belongs at row {shifted_y}, it is at {shifted_edge} (flat {flat_edge})"
    );
    assert!(shifted_edge - flat_edge > 5.0, "the shift is visible");

    // Beyond its fade distance the same parallax is off.
    let faded = parallax.with_fade(1.0, 2.0);
    let far = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_parallax(faded),
        &camera,
    );
    assert!(far == flat, "faded parallax changed the floor");
}
