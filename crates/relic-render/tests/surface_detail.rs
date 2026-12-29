//! GPU tests for surface detail: a [`DetailMap`] changes a surface only where it applies,
//! nothing at neutral values, lands where its UV scale and offset put it and tilts the normal
//! the way it says; [`Parallax`] shifts a recessed floor by the expected distance, and its march
//! and refinement hit where the CPU reference [`Parallax::trace`] does.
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

/// Checks that `frame` equals `plain` to the byte, and says by how much it does not.
fn assert_unchanged(what: &str, frame: &[u8], plain: &[u8]) {
    let differences = || frame.iter().zip(plain).map(|(a, b)| a.abs_diff(*b));
    assert!(
        frame == plain,
        "{what} changed the floor: {} of {} channels, by up to {}",
        differences().filter(|d| *d > 0).count(),
        plain.len(),
        differences().max().unwrap_or(0)
    );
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
        assert_unchanged(what, &frame, &plain);
    }
}

/// Detail texels are data: a detail texture flagged sRGB, as [`Texture2D::from_rgba8`] builds
/// it by default, reads its stored bytes rather than decoding them as colour, so its neutral
/// texel leaves the floor as it was and any other texel acts as it would in a linear texture.
#[test]
fn an_srgb_flagged_detail_texture_reads_its_bytes_as_data() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene();
    let camera = tilted_camera(50.0);
    let base = textured(&mut scene);
    let plain = floor(&gpu, &mut renderer, &mut scene, base, &camera);

    let n = DETAIL_NEUTRAL;
    // Built with the defaults a user reaches for first: sRGB, filtered, mipmapped.
    let neutral = scene.add_texture(Texture2D::from_rgba8(4, 4, [n, n, n, 255].repeat(16)));
    assert!(scene.texture(neutral).is_some_and(Texture2D::srgb));
    let frame = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_detail_map(DetailMap::new(neutral)),
        &camera,
    );
    assert_unchanged("an sRGB-flagged neutral detail map", &frame, &plain);
    // The data copy is uploaded once, not again each frame.
    let uploaded = renderer.cached_texture_count();
    let material = base.with_detail_map(DetailMap::new(neutral));
    floor(&gpu, &mut renderer, &mut scene, material, &camera);
    assert_eq!(renderer.cached_texture_count(), uploaded);

    let texel = [70, 190, 100, 255];
    let as_data = DetailMap::new(detail_texture(&mut scene, texel));
    let as_colour = DetailMap::new(texture(&mut scene, 1, 1, texel.to_vec(), true));
    let data = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_detail_map(as_data),
        &camera,
    );
    assert!(data != plain, "the detail texel changes the floor");
    let colour = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_detail_map(as_colour),
        &camera,
    );
    assert!(
        colour == data,
        "the sRGB flag changed how the detail texel reads"
    );
}

/// A few millimetres of floor seen from just above it: a pixel spans very little UV and very
/// little surface, which once fell under a fixed threshold and dropped the normal map.
fn close_up_camera() -> Camera {
    OrthographicCamera::new(0.004, 0.004, 0.01, 1.0).look_at_with_up(
        Vec3::new(-0.5, 0.05, 0.0),
        Vec3::new(-0.5, 0.0, 0.0),
        Vec3::NEG_Z,
    )
}

#[test]
fn normal_and_detail_maps_keep_their_relief_up_close() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene();
    let camera = close_up_camera();
    let mapped = textured(&mut scene);
    let mut flat = mapped;
    flat.normal_map = None;
    let centre = |frame: &[u8]| brightness(frame, W / 2, H / 2);

    let flat_frame = floor(&gpu, &mut renderer, &mut scene, flat, &camera);
    let mapped_frame = floor(&gpu, &mut renderer, &mut scene, mapped, &camera);
    assert!(centre(&flat_frame) > 30, "the floor is lit up close");
    assert!(
        centre(&mapped_frame).abs_diff(centre(&flat_frame)) > 12,
        "the normal map tilts the shading up close: {} vs flat {}",
        centre(&mapped_frame),
        centre(&flat_frame),
    );

    // The detail normal goes through the same tangent frame.
    let tilted = DetailMap::new(detail_texture(&mut scene, [DETAIL_NEUTRAL, 230, 128, 255]));
    let detailed = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        flat.with_detail_map(tilted),
        &camera,
    );
    assert!(
        centre(&detailed).abs_diff(centre(&flat_frame)) > 12,
        "the detail normal tilts the shading up close: {} vs flat {}",
        centre(&detailed),
        centre(&flat_frame),
    );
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

#[test]
fn detail_lands_where_its_uv_scale_and_offset_put_it() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    // Radiance, so that the ratios below are the detail map's, not the tone curve's.
    renderer.set_hdr_output(true);
    let mut scene = scene();
    let camera = top_camera();
    let base = StandardMaterial::new([0.8, 0.8, 0.8], 0.0, 0.6).with_rim(0.0);
    let plain = floor(&gpu, &mut renderer, &mut scene, base, &camera);
    // Two detail texels along `u`, repeating: a dark one, then a neutral one.
    let n = DETAIL_NEUTRAL;
    let grain = scene.add_texture(
        Texture2D::from_rgba8(2, 1, vec![40, n, n, 255, n, n, n, 255])
            .with_srgb(false)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::Repeat)
            .with_generate_mipmaps(false),
    );
    // Screen `x` runs along `u`. Tiled twice, the dark texel covers `u` in `[0, 0.25)` and
    // `[0.5, 0.75)`; shifted a quarter of a detail repeat, `[0, 0.125)`, `[0.375, 0.625)` and
    // `[0.875, 1)`. Each point checked lies under the other texel in the other case, and under
    // the neutral one at the base UV scale.
    for (offset, dark, neutral) in [
        (0.0, [0.125, 0.625], [0.375, 0.875]),
        (0.25, [0.4, 0.9], [0.2, 0.7]),
    ] {
        let detail = DetailMap::new(grain)
            .with_uv_scale(2.0, 1.0)
            .with_uv_offset(offset, 0.0);
        let frame = floor(
            &gpu,
            &mut renderer,
            &mut scene,
            base.with_detail_map(detail),
            &camera,
        );
        let at = |rgba: &[u8], u: f32| brightness(rgba, (u * W as f32) as u32, H / 2);
        for u in dark {
            let (before, after) = (at(&plain, u), at(&frame, u));
            assert!(
                after * 10 < before * 8,
                "offset {offset}: u = {u} is under the dark texel: {before} -> {after}"
            );
        }
        for u in neutral {
            let (before, after) = (at(&plain, u), at(&frame, u));
            assert!(
                before.abs_diff(after) <= 3,
                "offset {offset}: u = {u} is under the neutral texel: {before} -> {after}"
            );
        }
    }
}

#[test]
fn a_detail_normal_tilted_toward_u_faces_a_light_from_u() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let camera = top_camera();
    // Neutral albedo, a detail normal tilted toward `+u` (screen and world `+X`).
    let n = DETAIL_NEUTRAL;
    let brightness_lit_from = |renderer: &mut Renderer, x: f32, detail: bool| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_directional_light(DirectionalLight::new(Vec3::new(x, 0.35, 0.0), 1.0));
        let tilted = DetailMap::new(detail_texture(&mut scene, [n, 218, n, 255]));
        let base = StandardMaterial::new([0.8, 0.8, 0.8], 0.0, 0.9).with_rim(0.0);
        let material = if detail {
            base.with_detail_map(tilted)
        } else {
            base
        };
        let frame = floor(&gpu, renderer, &mut scene, material, &camera);
        brightness(&frame, W / 2, H / 2)
    };
    for (x, side) in [(1.0, "+u"), (-1.0, "-u")] {
        let flat = brightness_lit_from(&mut renderer, x, false);
        let tilted = brightness_lit_from(&mut renderer, x, true);
        if x > 0.0 {
            assert!(tilted > flat + 20, "lit from {side}: {flat} -> {tilted}");
        } else {
            assert!(tilted + 20 < flat, "lit from {side}: {flat} -> {tilted}");
        }
    }
}

/// Texels of the height alpha the march test reads: two waves along `u`.
const HEIGHT_TEXELS: usize = 64;

fn wave_height(u: f32) -> u8 {
    let h = 0.5 + 0.5 * (u * 4.0 * std::f32::consts::PI).cos();
    (h * 255.0).round() as u8
}

/// The height texture read as the GPU reads it: linearly filtered between texel centres and
/// clamped at the edges.
fn sampled_height(alpha: &[u8], u: f32) -> f32 {
    let x = u * alpha.len() as f32 - 0.5;
    let last = alpha.len() - 1;
    let i = (x.floor().max(0.0) as usize).min(last);
    let j = (i + 1).min(last);
    let t = (x - x.floor()).clamp(0.0, 1.0);
    let t = if x < 0.0 { 0.0 } else { t };
    (f32::from(alpha[i]) * (1.0 - t) + f32::from(alpha[j]) * t) / 255.0
}

#[test]
fn parallax_marches_and_refines_like_the_cpu_reference() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    // The ramp is read back as a scale, so it must not go through the display transform.
    renderer.set_hdr_output(true);
    let mut scene = scene();
    let degrees = 60.0_f32;
    let camera = tilted_camera(degrees);
    // An albedo that rises with `u`, so each pixel's colour tells which `u` its ray hit.
    let ramp: Vec<u8> = (0..=255u8).flat_map(|i| [i, i, i, 255]).collect();
    let albedo = scene.add_texture(
        Texture2D::from_rgba8(256, 1, ramp)
            .with_srgb(false)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_generate_mipmaps(false),
    );
    let alpha: Vec<u8> = (0..HEIGHT_TEXELS)
        .map(|i| wave_height((i as f32 + 0.5) / HEIGHT_TEXELS as f32))
        .collect();
    let texels: Vec<u8> = alpha.iter().flat_map(|a| [128, 128, 255, *a]).collect();
    let height = scene.add_texture(
        Texture2D::from_rgba8(HEIGHT_TEXELS as u32, 1, texels)
            .with_srgb(false)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_generate_mipmaps(false),
    );
    let base = StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0)
        .with_rim(0.0)
        .with_map(albedo)
        .with_normal_map(height);
    // Between 2 layers looking straight down and 8 at grazing angles: 5 at 60 degrees.
    let parallax = Parallax::new(0.2).with_steps(2, 8);
    assert_eq!(parallax.steps_for(degrees.to_radians().cos()), 5);

    let flat = floor(&gpu, &mut renderer, &mut scene, base, &camera);
    let marched = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        base.with_parallax(parallax),
        &camera,
    );

    // The floor spans `x` in `-1..1`, `u = (x + 1) / 2`; the screen row of `u`.
    let row_of = |u: f32| {
        let [_, y] = camera
            .project_to_screen(Vec3::new(2.0 * u - 1.0, 0.0, 0.0), W as f32, H as f32)
            .expect("on screen");
        y
    };
    let column = W / 2;
    // The unshifted floor maps `u` to a brightness.
    let lit = |u: f32| {
        let y = row_of(u) - 0.5;
        let (y0, t) = (y.floor(), y - y.floor());
        let (a, b) = (
            brightness(&flat, column, y0 as u32) as f32,
            brightness(&flat, column, y0 as u32 + 1) as f32,
        );
        a + (b - a) * t
    };
    assert!(
        lit(0.9) > lit(0.1) + 300.0,
        "the ramp reads: {} {}",
        lit(0.1),
        lit(0.9)
    );

    let (s, c) = degrees.to_radians().sin_cos();
    let toward_eye = Vec3::new(s, 0.0, c);
    let height_at = |p: relic_core::glam::Vec2| sampled_height(&alpha, p.x);
    let mut errors = Vec::new();
    for y in 0..H {
        // The `u` whose row is `y`, by bisection.
        let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if row_of(mid) < y as f32 + 0.5 {
                lo = mid
            } else {
                hi = mid
            }
        }
        let u = 0.5 * (lo + hi);
        let hit = parallax.trace(height_at, relic_core::glam::Vec2::new(u, 0.5), toward_eye);
        if !(0.35..0.95).contains(&u) || !(0.05..0.95).contains(&hit.x) {
            continue;
        }
        let expected = lit(hit.x);
        let got = brightness(&marched, column, y) as f32;
        // In units of `u`, through the slope of the ramp.
        let slope = (lit(hit.x + 0.02) - lit(hit.x - 0.02)) / 0.04;
        errors.push(((got - expected) / slope).abs());
    }
    assert!(errors.len() > 20, "enough rows compared: {}", errors.len());
    errors.sort_by(f32::total_cmp);
    let median = errors[errors.len() / 2];
    let worst = errors[errors.len() - 1];
    assert!(
        median < 0.01 && worst < 0.03,
        "the shader's hits stray from the reference by a median {median} and up to {worst} in u"
    );
}

#[test]
fn procedural_surface_weathering_accumulates_snow_on_upward_faces() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = scene();
    let camera = top_camera();

    let dark_stone = StandardMaterial::new([0.08, 0.07, 0.06], 0.0, 0.85).with_rim(0.0);
    let bare = floor(&gpu, &mut renderer, &mut scene, dark_stone, &camera);

    let snowy = floor(
        &gpu,
        &mut renderer,
        &mut scene,
        dark_stone.with_weathering(relic_core::SurfaceWeathering::snow(0.95)),
        &camera,
    );

    let bare_b = brightness(&bare, W / 2, H / 2);
    let snowy_b = brightness(&snowy, W / 2, H / 2);
    assert!(
        snowy_b > bare_b + 60,
        "snow weathering must brighten upward-facing stone floor: bare={bare_b}, snowy={snowy_b}"
    );
}
