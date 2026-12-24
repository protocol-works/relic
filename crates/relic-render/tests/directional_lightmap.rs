//! GPU tests for directional lightmaps: a lightmap's direction texture lets a normal map keep
//! its relief under baked light, and changes nothing on a surface without one.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, Lightmap, LightmapFilter, Mesh, OrthographicCamera,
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
fn camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// A scene with every built-in light switched off, so the floor shows only its baked light.
fn dark_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

fn linear_texture(scene: &mut Scene, width: u32, height: u32, rgba: Vec<u8>) -> TextureId {
    scene.add_texture(
        Texture2D::from_rgba8(width, height, rgba)
            .with_srgb(false)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge),
    )
}

/// A `4 × 4` lightmap of even grey light.
fn grey_lightmap(scene: &mut Scene, filter: LightmapFilter) -> Lightmap {
    let id = scene.add_texture(
        Texture2D::from_rgba8(4, 4, [150, 150, 150, 255].repeat(16))
            .with_srgb(false)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_generate_mipmaps(false),
    );
    Lightmap::new(id).with_filter(filter)
}

/// A `4 × 4` direction texture of light that all comes from `toward` (world space).
fn direction_texture(scene: &mut Scene, toward: Vec3) -> TextureId {
    let d = toward.normalize();
    let byte = |v: f32| ((v * 0.5 + 0.5) * 255.0).round() as u8;
    let texel = [byte(d.x), byte(d.y), byte(d.z), 255];
    scene.add_texture(
        Texture2D::from_rgba8(4, 4, texel.repeat(16))
            .with_srgb(false)
            .with_wrap(TextureWrap::ClampToEdge)
            .with_generate_mipmaps(false),
    )
}

/// A `2 × 1` normal map whose `u < 0.5` half tilts the normal 45 degrees toward `+X` (the
/// direction `u` runs on the floor) and whose other half tilts it toward `-X`.
fn ridged_normal_map(scene: &mut Scene) -> TextureId {
    linear_texture(scene, 2, 1, vec![218, 128, 218, 255, 37, 128, 218, 255])
}

fn white() -> StandardMaterial {
    StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0).with_rim(0.0)
}

struct Frame {
    rgba: Vec<u8>,
}

impl Frame {
    /// Brightness (sum of the channels) at the projection of the floor point `(x, 0, z)`.
    fn at(&self, camera: &Camera, x: f32, z: f32) -> f32 {
        let [sx, sy] = camera
            .project_to_screen(Vec3::new(x, 0.0, z), W as f32, H as f32)
            .expect("point projects on screen");
        let i = (((sy as u32).min(H - 1) * W + (sx as u32).min(W - 1)) * 4) as usize;
        self.rgba[i..i + 3].iter().map(|c| f32::from(*c)).sum()
    }
}

fn render(gpu: &GpuContext, renderer: &mut Renderer, scene: &Scene) -> Frame {
    let target = OffscreenTarget::new(&gpu.device, W, H, TargetFormats::default());
    renderer.render(&gpu.device, &gpu.queue, scene, &camera(), &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    Frame { rgba }
}

/// Renders a floor of `material` lit by `lightmap` alone.
fn floor_frame(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    scene: &mut Scene,
    material: StandardMaterial,
    lightmap: Lightmap,
) -> Frame {
    let node =
        scene.add_mesh(Mesh::new(PlaneGeometry::new(2.0, 2.0), material).with_lightmap(lightmap));
    let frame = render(gpu, renderer, scene);
    scene.remove_node(node);
    frame
}

#[test]
fn a_normal_mapped_floor_shows_relief_under_a_directional_lightmap() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    // The half-Lambert ratios hold in radiance, before the display transform.
    renderer.set_hdr_output(true);
    let cam = camera();
    for filter in [LightmapFilter::Texture, LightmapFilter::Bicubic] {
        let mut scene = dark_scene();
        let lightmap = grey_lightmap(&mut scene, filter);
        // The baked light comes from up and to the `+X` side.
        let direction = direction_texture(&mut scene, Vec3::new(1.0, 1.0, 0.0));
        let ridged = white().with_normal_map(ridged_normal_map(&mut scene));

        let lit = floor_frame(
            &gpu,
            &mut renderer,
            &mut scene,
            ridged,
            lightmap.with_direction(direction),
        );
        let (toward, away) = (lit.at(&cam, -0.5, 0.0), lit.at(&cam, 0.5, 0.0));
        // Half-Lambert: tilted toward the light 1.0 / 0.854 of the flat light, away 0.5 / 0.854,
        // twice as much in linear light and still well apart once encoded.
        assert!(
            toward > away * 1.2 && away > 20.0,
            "{filter:?}: tilted toward the light {toward}, away {away}"
        );

        // Without its direction the same lightmap lights both halves alike, as it always did.
        let flat = floor_frame(&gpu, &mut renderer, &mut scene, ridged, lightmap);
        let (left, right) = (flat.at(&cam, -0.5, 0.0), flat.at(&cam, 0.5, 0.0));
        assert_eq!(left, right, "{filter:?}: no relief without a direction");
        assert!(
            toward > left && away < left,
            "{filter:?}: the rebalance moves light between the halves around {left}"
        );
    }
}

#[test]
fn a_floor_without_a_normal_map_looks_the_same_with_or_without_a_direction() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    for filter in [LightmapFilter::Texture, LightmapFilter::Bicubic] {
        let mut scene = dark_scene();
        let lightmap = grey_lightmap(&mut scene, filter);
        let plain = floor_frame(&gpu, &mut renderer, &mut scene, white(), lightmap);
        assert!(plain.rgba.iter().any(|c| *c > 40), "the floor is lit");
        // Even light from a grazing direction leaves an unmapped surface exactly as it was.
        for toward in [Vec3::new(1.0, 1.0, 0.0), Vec3::new(-0.3, 0.2, 1.0), Vec3::Y] {
            let direction = direction_texture(&mut scene, toward);
            let directional = lightmap.with_direction(direction);
            let frame = floor_frame(&gpu, &mut renderer, &mut scene, white(), directional);
            assert!(
                frame.rgba == plain.rgba,
                "{filter:?}: light from {toward} changed an unmapped floor"
            );
        }
    }
}

#[test]
fn a_lightmap_without_a_direction_ignores_the_normal_map_as_before() {
    let Some(gpu) = gpu() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let mut scene = dark_scene();
    let lightmap = grey_lightmap(&mut scene, LightmapFilter::Bicubic);
    let ridged = white().with_normal_map(ridged_normal_map(&mut scene));
    let plain = floor_frame(&gpu, &mut renderer, &mut scene, white(), lightmap);
    let mapped = floor_frame(&gpu, &mut renderer, &mut scene, ridged, lightmap);
    assert!(
        mapped.rgba == plain.rgba,
        "a lightmap without a direction lights a normal-mapped floor like a flat one"
    );

    // A direction texture that goes missing leaves the lightmap as it was without one.
    let gone = lightmap.with_direction(TextureId::from_raw(9_999));
    let missing = floor_frame(&gpu, &mut renderer, &mut scene, ridged, gone);
    assert!(missing.rgba == plain.rgba, "a missing direction is ignored");
}
