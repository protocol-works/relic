//! Regression tests for Track A lighting and material upgrades:
//! * Projected spotlight gobo / cookie textures (`SpotLight::with_gobo`), including alpha-masked
//!   cookies, PCF shadow combination, surface-detail compatibility, and multi-gobo 2D atlas packing.
//! * Decoupled `Scene::studio_fill_intensity` independent of `Scene::environment_intensity` (plus
//!   TAA scene-watch invalidation).
//! * Physically grounded, height/AO/normal-cavity-modulated `StandardMaterial::wetness` and
//!   lossless `InstanceData` fog + wetness packing.

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DetailMap, DirectionalLight, EnvironmentConfig,
    EnvironmentMap, Mesh, OrthographicCamera, PerspectiveCamera, PlaneGeometry, Scene,
    SphereGeometry, SpotLight, StandardMaterial, Texture2D, TextureFilter, TextureId, TextureWrap,
};
use relic_render::{
    EffectComposer, GpuContext, InstanceData, OffscreenTarget, PostProcessConfig, Renderer,
    TaaConfig, TargetFormats,
};

const W: u32 = 128;
const H: u32 = 128;

fn gpu() -> Option<GpuContext> {
    GpuContext::headless()
        .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
        .ok()
}

struct Frame(Vec<u8>);

impl Frame {
    /// The frame as displayed: tone mapped by the direct output path.
    fn render(gpu: &GpuContext, scene: &Scene, camera: &Camera) -> Self {
        Self::render_with(gpu, scene, camera, false)
    }

    /// The frame's radiance, clipped to `[0, 1]`: light and material colours as they add up, before
    /// the display transform mixes the channels.
    fn radiance(gpu: &GpuContext, scene: &Scene, camera: &Camera) -> Self {
        Self::render_with(gpu, scene, camera, true)
    }

    fn render_with(gpu: &GpuContext, scene: &Scene, camera: &Camera, linear: bool) -> Self {
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, W, H, formats);
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.set_hdr_output(linear);
        renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
        Self(target.read_rgba(&gpu.device, &gpu.queue).expect("readback"))
    }

    fn patch(&self, camera: &Camera, point: Vec3, half: i32) -> [f32; 3] {
        let [sx, sy] = camera
            .project_to_screen(point, W as f32, H as f32)
            .expect("point on screen");
        let (cx, cy) = (sx as i32, sy as i32);
        let (mut sum, mut n) = ([0.0_f32; 3], 0.0_f32);
        for dy in -half..=half {
            for dx in -half..=half {
                let x = (cx + dx).clamp(0, W as i32 - 1) as u32;
                let y = (cy + dy).clamp(0, H as i32 - 1) as u32;
                let i = ((y * W + x) * 4) as usize;
                sum[0] += f32::from(self.0[i]);
                sum[1] += f32::from(self.0[i + 1]);
                sum[2] += f32::from(self.0[i + 2]);
                n += 1.0;
            }
        }
        sum.map(|c| c / n)
    }
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn unlit_exterior_scene() -> Scene {
    Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0)
}

fn top_down_ortho(half_extent: f32) -> Camera {
    OrthographicCamera::new(half_extent, 1.0, 0.1, 30.0).look_at_with_up(
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

#[test]
fn instance_data_packs_wetness_and_fog_independently_in_192_bytes() {
    assert_eq!(std::mem::size_of::<InstanceData>(), 192);
    let base = InstanceData::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, [1.0; 3]);
    assert_eq!(base.scale_fog[3], 1.0);
    assert_eq!(base.wetness(), 0.0);

    let wet_fogged = base.with_wetness(0.65);
    assert!(wet_fogged.scale_fog[3] > 0.5, "stays fogged");
    assert!((wet_fogged.wetness() - 0.65).abs() < 1e-6);

    let wet_then_unfogged = wet_fogged.unfogged();
    assert!(wet_then_unfogged.scale_fog[3] <= 0.0, "unfogged");
    assert!((wet_then_unfogged.wetness() - 0.65).abs() < 1e-6);

    let unfogged_then_wet = base.unfogged().with_wetness(0.65);
    assert_eq!(
        unfogged_then_wet.scale_fog[3],
        wet_then_unfogged.scale_fog[3]
    );
    assert_eq!(unfogged_then_wet.with_wetness(0.0).scale_fog[3], 0.0);
}

#[test]
fn spot_light_projects_rgba_gobo_cookie_combines_with_shadows_and_detail_maps() {
    let Some(gpu) = gpu() else { return };
    let cam = top_down_ortho(2.5);

    // 2x2 linear RGBA gobo:
    //   row 0 (top, -Z):    left (-X) = Red,  right (+X) = Green
    //   row 1 (bottom, +Z): left (-X) = Blue, right (+X) = Transparent cookie cutout (alpha = 0)
    let gobo_rgba = vec![
        255, 0, 0, 255, 0, 255, 0, 255, // top row
        0, 0, 255, 255, 255, 255, 255, 0, // bottom row
    ];

    let mut scene = unlit_exterior_scene();
    let gobo_id = scene.add_texture(
        Texture2D::from_linear_rgba8(2, 2, gobo_rgba)
            .with_filter(TextureFilter::Nearest)
            .with_wrap(TextureWrap::ClampToEdge),
    );
    let detail_id = scene.add_texture(Texture2D::from_linear_rgba8(1, 1, vec![128, 128, 128, 255]));
    // Exercise the surface-detail pipeline layout simultaneously (16-texture downlevel budget).
    let floor_mat = StandardMaterial::dielectric_hex(0xffffff, 0.9)
        .with_rim(0.0)
        .with_detail_map(DetailMap::new(detail_id));
    scene.add_mesh(Mesh::new(PlaneGeometry::new(6.0, 6.0), floor_mat));

    let spot_base = SpotLight::look_at(
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::ZERO,
        0xffffff,
        36.0,
        12.0,
        0.65,
    )
    .with_angles(0.55, 0.65);
    scene.add_spot_light(spot_base.with_gobo(gobo_id));

    let frame = Frame::radiance(&gpu, &scene, &cam);
    // Spot looks down -Y with up = +Z, so camera right is -X and camera up is +Z:
    // check the 4 quadrants symmetrically and verify Red, Green, Blue, and Black (alpha = 0) all appear!
    let corners = [
        Vec3::new(-0.8, 0.0, -0.8),
        Vec3::new(0.8, 0.0, -0.8),
        Vec3::new(-0.8, 0.0, 0.8),
        Vec3::new(0.8, 0.0, 0.8),
    ];
    let samples: Vec<[f32; 3]> = corners.iter().map(|&p| frame.patch(&cam, p, 2)).collect();

    assert!(
        samples
            .iter()
            .any(|p| p[0] > 120.0 && p[1] < 20.0 && p[2] < 20.0),
        "expected a pure red gobo quadrant, got {samples:?}"
    );
    assert!(
        samples
            .iter()
            .any(|p| p[1] > 120.0 && p[0] < 20.0 && p[2] < 20.0),
        "expected a pure green gobo quadrant, got {samples:?}"
    );
    assert!(
        samples
            .iter()
            .any(|p| p[2] > 120.0 && p[0] < 20.0 && p[1] < 20.0),
        "expected a pure blue gobo quadrant, got {samples:?}"
    );
    assert!(
        samples.iter().any(|p| luma(*p) < 5.0),
        "expected transparent alpha = 0 gobo quadrant to block illumination, got {samples:?}"
    );

    // Invalid / missing gobo TextureId falls back cleanly to white 1x1 dummy texture.
    scene.spot_lights_mut()[0].gobo = Some(TextureId::from_raw(999));
    let fallback = Frame::radiance(&gpu, &scene, &cam);
    for &corner in &corners {
        let px = fallback.patch(&cam, corner, 2);
        assert!(
            px[0] > 100.0 && (px[0] - px[1]).abs() < 8.0 && (px[1] - px[2]).abs() < 8.0,
            "missing gobo texture must fall back to neutral white light, got {px:?}"
        );
    }

    // Shadow-casting + gobo combine multiplicatively.
    let solid_cyan = scene.add_texture(Texture2D::solid_rgba8([0, 255, 255, 255], false));
    scene.spot_lights_mut()[0] = spot_base.with_cast_shadow(true).with_gobo(solid_cyan);
    scene.add_mesh(
        Mesh::new(BoxGeometry::cube(0.7), StandardMaterial::obsidian()).with_xyz(0.0, 1.5, 0.0),
    );
    let persp = PerspectiveCamera::new(0.85, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 4.5, 5.5), Vec3::ZERO)
        .into_camera();
    let shadowed = Frame::radiance(&gpu, &scene, &persp);
    let under_box = shadowed.patch(&persp, Vec3::ZERO, 2);
    let lit_beside = shadowed.patch(&persp, Vec3::new(1.1, 0.0, 0.0), 2);
    assert!(
        luma(under_box) < 10.0
            && lit_beside[1] > 100.0
            && lit_beside[2] > 100.0
            && lit_beside[0] < 20.0,
        "shadowed gobo must block under caster ({under_box:?}) and tint cyan beside ({lit_beside:?})"
    );
}

#[test]
fn multiple_spot_lights_with_distinct_gobo_textures_pack_without_bleeding() {
    let Some(gpu) = gpu() else { return };
    let cam = top_down_ortho(4.0);

    let mut scene = unlit_exterior_scene();
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(10.0, 10.0),
        StandardMaterial::dielectric_hex(0xffffff, 0.9).with_rim(0.0),
    ));
    let red_gobo = scene.add_texture(Texture2D::solid_rgba8([255, 0, 0, 255], false));
    let blue_gobo = scene.add_texture(Texture2D::solid_rgba8([0, 0, 255, 255], false));

    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(-2.0, 3.5, 0.0),
            Vec3::new(-2.0, 0.0, 0.0),
            0xffffff,
            28.0,
            10.0,
            0.45,
        )
        .with_gobo(red_gobo),
    );
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(2.0, 3.5, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            0xffffff,
            28.0,
            10.0,
            0.45,
        )
        .with_gobo(blue_gobo),
    );

    let frame = Frame::radiance(&gpu, &scene, &cam);
    let left = frame.patch(&cam, Vec3::new(-2.0, 0.0, 0.0), 2);
    let right = frame.patch(&cam, Vec3::new(2.0, 0.0, 0.0), 2);
    assert!(
        left[0] > 130.0 && left[2] < 15.0,
        "left spot must project red gobo without blue atlas bleed, got {left:?}"
    );
    assert!(
        right[2] > 130.0 && right[0] < 15.0,
        "right spot must project blue gobo without red atlas bleed, got {right:?}"
    );
}

#[test]
fn studio_fill_intensity_decouples_from_environment_intensity_and_notifies_taa() {
    let Some(gpu) = gpu() else { return };
    let cam = PerspectiveCamera::new(0.7, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.6), Vec3::ZERO)
        .into_camera();

    // Primary sun shines FROM -Z (backlighting the front +Z hemisphere of the sphere!), so the
    // front face receives zero direct sun and zero ambient — only studio counter-fill / rim + IBL.
    let build = |env_intensity: f32, studio_fill: f32, chrome: bool| {
        let mat = if chrome {
            StandardMaterial::metal([1.0, 1.0, 1.0], 0.06).with_rim(0.0)
        } else {
            StandardMaterial::dielectric([0.85, 0.85, 0.85], 0.95).with_rim(0.5)
        };
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.0))
            .with_directional_light(DirectionalLight::new(Vec3::NEG_Z, 1.0))
            .with_environment(
                EnvironmentConfig::new(EnvironmentMap::sunset_sky(64, 32, Vec3::NEG_Z))
                    .with_skybox(false),
            )
            .with_environment_intensity(env_intensity)
            .with_studio_fill_intensity(studio_fill);
        scene.add_mesh(Mesh::new(SphereGeometry::new(1.0, 32), mat));
        scene
    };

    // 1) Matte sphere with rim: disabling `studio_fill_intensity` removes the cool studio
    //    counter-fill and Fresnel rim even while `environment_intensity = 1.0` stays active.
    let matte_with_fill = Frame::radiance(&gpu, &build(1.0, 1.0, false), &cam);
    let matte_no_fill = Frame::radiance(&gpu, &build(1.0, 0.0, false), &cam);
    let center_with = matte_with_fill.patch(&cam, Vec3::new(0.0, 0.0, 1.0), 2);
    let center_without = matte_no_fill.patch(&cam, Vec3::new(0.0, 0.0, 1.0), 2);
    let rim_with = matte_with_fill.patch(&cam, Vec3::new(0.82, 0.0, 0.57), 1);
    let rim_without = matte_no_fill.patch(&cam, Vec3::new(0.82, 0.0, 0.57), 1);
    assert!(
        center_with[2] > center_without[2] + 28.0 && rim_with[2] > rim_without[2] + 28.0,
        "studio_fill_intensity = 0.0 must remove cool counter-fill/rim (center {center_with:?} vs {center_without:?}; rim {rim_with:?} vs {rim_without:?})"
    );

    // 2) Mirror-chrome sphere (`rim = 0`): `studio_fill_intensity = 0.0` preserves HDR IBL
    //    reflections when `environment_intensity = 1.0`.
    let chrome_ibl_only = Frame::radiance(&gpu, &build(1.0, 0.0, true), &cam);
    let chrome_dark = Frame::radiance(&gpu, &build(0.0, 0.0, true), &cam);
    let refl_on = luma(chrome_ibl_only.patch(&cam, Vec3::new(0.0, 0.35, 0.93), 2));
    let refl_off = luma(chrome_dark.patch(&cam, Vec3::new(0.0, 0.35, 0.93), 2));
    assert!(
        refl_on > refl_off + 60.0,
        "HDR IBL specular reflection must stay active when studio_fill_intensity = 0.0 ({refl_on} vs {refl_off})"
    );

    // 3) Backwards compatibility: `environment_intensity = 0.0` with default
    //    `studio_fill_intensity = 1.0` produces zero cool studio counter-fill and zero rim.
    let fill_without_env = Frame::radiance(&gpu, &build(0.0, 1.0, false), &cam);
    let fill_only_center = luma(fill_without_env.patch(&cam, Vec3::new(0.0, 0.0, 1.0), 2));
    let fill_only_rim = luma(fill_without_env.patch(&cam, Vec3::new(0.82, 0.0, 0.57), 1));
    assert!(
        fill_only_center < 2.0 && fill_only_rim < 2.0,
        "environment_intensity = 0.0 must suppress studio counter-fill and rim even with default studio_fill_intensity = 1.0 (center={fill_only_center}, rim={fill_only_rim})"
    );

    // 4) TAA SceneWatch detects edits to `scene.studio_fill_intensity`.
    let formats = TargetFormats::default();
    let out = OffscreenTarget::new(&gpu.device, 64, 64, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut composer = EffectComposer::new(&gpu.device, 64, 64, formats.samples);
    composer.set_config(PostProcessConfig::new().with_taa(TaaConfig::new().with_samples(4)));
    let mut taa_scene = build(1.0, 1.0, false);
    for _ in 0..12 {
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &taa_scene,
            &cam,
            &out,
        );
    }
    assert!(!composer.taa_settling(), "TAA must converge on still scene");
    taa_scene.set_studio_fill_intensity(0.0);
    renderer.render_with_composer(
        &mut composer,
        &gpu.device,
        &gpu.queue,
        &taa_scene,
        &cam,
        &out,
    );
    assert!(
        composer.taa_settling(),
        "changing studio_fill_intensity must reopen TAA accumulation"
    );
}

#[test]
fn material_wetness_darkens_porous_albedo_sharpens_specular_and_pools_in_cavities() {
    let Some(gpu) = gpu() else { return };

    // 1) Porosity diffuse darkening vs specular highlight sharpening on rough stone.
    let cam = PerspectiveCamera::new(0.7, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 3.0, 4.0), Vec3::ZERO)
        .into_camera();
    let render_stone = |wetness: f32| {
        let mut scene = Scene::new()
            .with_background(0x000000)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.45))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 3.0, -4.0), 1.4))
            .with_environment_intensity(0.0)
            .with_studio_fill_intensity(0.0);
        let stone = StandardMaterial::dielectric_hex(0xb88968, 0.88)
            .with_rim(0.0)
            .with_wetness(wetness);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(8.0, 8.0), stone));
        Frame::render(&gpu, &scene, &cam)
    };
    let dry = render_stone(0.0);
    let soaked = render_stone(1.0);

    // Off-specular side (`x = 1.6`): diffuse dominates, so wet porosity darkening lowers luma.
    let dry_diffuse = luma(dry.patch(&cam, Vec3::new(1.6, 0.0, 0.6), 2));
    let wet_diffuse = luma(soaked.patch(&cam, Vec3::new(1.6, 0.0, 0.6), 2));
    assert!(
        wet_diffuse < dry_diffuse - 25.0,
        "wet porous dielectric must darken off-specular diffuse ({wet_diffuse} vs {dry_diffuse})"
    );

    // Mirror reflection point (`origin`, where view = (0, 3, 4) reflects to sun = (0, 3, -4)):
    // sharpened wet water-coat roughness + boosted Fresnel F0 must produce a much brighter peak!
    let dry_spec = luma(dry.patch(&cam, Vec3::ZERO, 1));
    let wet_spec = luma(soaked.patch(&cam, Vec3::ZERO, 1));
    assert!(
        wet_spec > dry_spec + 35.0,
        "wet surface must sharpen and boost specular reflection at mirror angle ({wet_spec} vs {dry_spec})"
    );

    // 2) Heightmap cavity modulation: left half has depressed height (`alpha = 20`), right half has
    //    peak height (`alpha = 255`) in the normal map's alpha channel.
    let ortho = top_down_ortho(2.0);
    let render_height_modulated = |wetness: f32| {
        let mut scene = unlit_exterior_scene().with_ambient_light(AmbientLight::new(0xffffff, 0.9));
        let height_normal = scene.add_texture(
            Texture2D::from_linear_rgba8(2, 1, vec![128, 128, 255, 20, 128, 128, 255, 255])
                .with_filter(TextureFilter::Nearest)
                .with_wrap(TextureWrap::ClampToEdge),
        );
        let mat = StandardMaterial::dielectric_hex(0xc29b78, 0.85)
            .with_rim(0.0)
            .with_normal_map(height_normal)
            .with_wetness(wetness);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(4.0, 4.0), mat));
        Frame::render(&gpu, &scene, &ortho)
    };

    let dry_split = render_height_modulated(0.0);
    let damp_split = render_height_modulated(0.36);

    let dry_cavity = luma(dry_split.patch(&ortho, Vec3::new(-1.0, 0.0, 0.0), 2));
    let dry_peak = luma(dry_split.patch(&ortho, Vec3::new(1.0, 0.0, 0.0), 2));
    assert!(
        (dry_cavity - dry_peak).abs() < 2.0,
        "at wetness = 0.0 heightmap cavities must not alter dry shading ({dry_cavity} vs {dry_peak})"
    );

    let damp_cavity = luma(damp_split.patch(&ortho, Vec3::new(-1.0, 0.0, 0.0), 2));
    let damp_peak = luma(damp_split.patch(&ortho, Vec3::new(1.0, 0.0, 0.0), 2));
    assert!(
        damp_cavity < damp_peak - 15.0,
        "at intermediate wetness cavities must absorb moisture and darken more than peaks ({damp_cavity} vs {damp_peak})"
    );
}
