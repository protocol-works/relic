//! GPU regression tests for Wave 6 colored / stained-glass volumetric spotlight gobo beams and
//! analytic room-AABB raymarch clipping across both [`LightShaftConfig`] (`Features::empty()`)
//! and [`FroxelFogConfig`] (`--features compute`).

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, Scene, SpotLight,
    StandardMaterial, Texture2D, TextureFilter, TextureWrap,
};
#[cfg(feature = "compute")]
use relic_render::FroxelFogConfig;
use relic_render::{
    EffectComposer, GpuContext, LightShaftConfig, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats, ToneMapping,
};

fn avg_rgb_3x3(rgba: &[u8], w: u32, h: u32, cx: u32, cy: u32) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    let mut n = 0.0_f32;
    for dy in -1..=1_i32 {
        for dx in -1..=1_i32 {
            let x = (cx as i32 + dx).clamp(0, w as i32 - 1) as u32;
            let y = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
            let i = ((y * w + x) * 4) as usize;
            sum[0] += f32::from(rgba[i]);
            sum[1] += f32::from(rgba[i + 1]);
            sum[2] += f32::from(rgba[i + 2]);
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn raw_post() -> PostProcessConfig {
    PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa()
        .with_tone_mapping(ToneMapping::None)
}

/// Builds a `64 × 64` stained-glass gobo texture whose left half (`u < 0.46`) is pure ruby red,
/// center strip (`0.46..=0.54`) is opaque black lead, and right half (`u > 0.54`) is pure sapphire
/// blue.
fn split_red_blue_gobo() -> Texture2D {
    let size = 64_usize;
    let mut rgba = vec![0_u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let px = if x < 29 {
                [255, 0, 0, 255]
            } else if x > 34 {
                [0, 32, 255, 255]
            } else {
                [0, 0, 0, 255]
            };
            let idx = (y * size + x) * 4;
            rgba[idx..idx + 4].copy_from_slice(&px);
        }
    }
    Texture2D::from_rgba8(size as u32, size as u32, rgba)
        .with_wrap(TextureWrap::ClampToEdge)
        .with_filter(TextureFilter::Linear)
}

/// Pitch-black enclosure back-wall far behind the volumetric beam so mid-air pixels contain pure
/// volumetric scattering with zero surface reflection.
fn dark_backdrop_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_environment_intensity(0.0)
        .with_studio_fill_intensity(0.0)
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0).with_cast_shadow(false));
    let black = StandardMaterial::from_hex(0x000000).with_roughness(1.0);
    scene.add_mesh(Mesh::new(BoxGeometry::new(40.0, 30.0, 0.5), black).with_xyz(0.0, 0.0, -16.0));
    scene
}

#[test]
fn light_shafts_stained_glass_gobo_projects_colored_volumetric_beams() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160_u32, 120_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let shaft_cfg = LightShaftConfig::new()
        .with_intensity(2.2)
        .with_density(0.12)
        .with_max_distance(14.0)
        .with_steps(48)
        .with_anisotropy(0.0);

    let mut scene = dark_backdrop_scene();
    let gobo = scene.add_texture(split_red_blue_gobo());
    // Spotlight aimed toward the camera from (-Z) so gobo U maps cleanly left-to-right across X,
    // while the black back-wall sits behind the light (`z = -16`) and never receives spot light.
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(0.0, 0.0, -8.0),
            Vec3::new(0.0, 0.0, 2.0),
            0xffffff,
            180.0,
            18.0,
            0.55,
        )
        .with_angles(0.48, 0.55)
        .with_cast_shadow(true)
        .with_gobo(gobo),
    );
    let cam = PerspectiveCamera::new(0.8, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -8.0))
        .into_camera();

    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, raw_post());
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // 1. Shafts disabled -> pure black mid-air pixels.
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let off_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert!(
        luma(avg_rgb_3x3(&off_rgba, w, h, w / 3, h / 2)) < 1.0,
        "mid-air background without shafts must be dark"
    );

    // 2. Shafts enabled with split red/blue stained-glass gobo -> vivid red & blue beams!
    composer.set_config(raw_post().with_light_shafts(shaft_cfg));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let stained_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let left = avg_rgb_3x3(&stained_rgba, w, h, w * 3 / 8, h / 2);
    let right = avg_rgb_3x3(&stained_rgba, w, h, w * 5 / 8, h / 2);
    // Depending on spotlight view-space +X orientation facing +Z, one side is red and one is blue.
    let (red_side, blue_side) = if left[0] >= right[0] {
        (left, right)
    } else {
        (right, left)
    };
    assert!(
        red_side[0] > 45.0 && red_side[0] > red_side[2] * 4.0 && red_side[1] < 10.0,
        "expected vivid ruby-red volumetric shaft on red gobo half, got {red_side:?}"
    );
    assert!(
        blue_side[2] > 45.0 && blue_side[2] > blue_side[0] * 4.0,
        "expected vivid sapphire-blue volumetric shaft on blue gobo half, got {blue_side:?}"
    );

    // 3. Removing the gobo from the same white spotlight yields an untinted neutral white beam.
    scene.spot_lights_mut()[0].gobo = None;
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let white_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let white_sample = avg_rgb_3x3(&white_rgba, w, h, w * 3 / 8, h / 2);
    assert!(
        white_sample[0] > 45.0 && (white_sample[0] - white_sample[2]).abs() < 4.0,
        "spotlight without gobo must project neutral white shafts, got {white_sample:?}"
    );
}

#[test]
fn light_shafts_multi_gobo_atlas_projects_distinct_colored_spotlights() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160_u32, 100_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut scene = dark_backdrop_scene();
    let red_tex = scene.add_texture(
        Texture2D::solid_rgba8([255, 0, 0, 255], true).with_wrap(TextureWrap::ClampToEdge),
    );
    let emerald_tex = scene.add_texture(
        Texture2D::solid_rgba8([0, 255, 48, 255], true).with_wrap(TextureWrap::ClampToEdge),
    );
    // Two disjoint vertical spotlight cones at x = -3.0 and x = +3.0 with two distinct gobo
    // textures trigger GoboAtlasCache's 2x2 packed Rgba16Float multi-gobo atlas.
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(-3.0, 3.5, -6.0),
            Vec3::new(-3.0, -3.5, -6.0),
            0xffffff,
            240.0,
            14.0,
            0.28,
        )
        .with_cast_shadow(true)
        .with_gobo(red_tex),
    );
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(3.0, 3.5, -6.0),
            Vec3::new(3.0, -3.5, -6.0),
            0xffffff,
            240.0,
            14.0,
            0.28,
        )
        .with_cast_shadow(true)
        .with_gobo(emerald_tex),
    );
    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 2.5), Vec3::new(0.0, 0.0, -6.0))
        .into_camera();

    let cfg = raw_post().with_light_shafts(
        LightShaftConfig::new()
            .with_intensity(2.0)
            .with_density(0.12)
            .with_max_distance(14.0)
            .with_steps(40)
            .with_anisotropy(0.0),
    );
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, 1, cfg);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let left_beam = avg_rgb_3x3(&rgba, w, h, w / 4, h / 2);
    let right_beam = avg_rgb_3x3(&rgba, w, h, w * 3 / 4, h / 2);
    assert!(
        left_beam[0] > 40.0 && left_beam[0] > left_beam[1] * 4.0,
        "left multi-gobo beam should be pure red, got {left_beam:?}"
    );
    assert!(
        right_beam[1] > 40.0 && right_beam[1] > right_beam[0] * 4.0,
        "right multi-gobo beam should be pure emerald green, got {right_beam:?}"
    );
}

#[test]
fn light_shafts_aabb_bounds_clip_zeroes_rays_outside_room_volume() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let (w, h) = (160_u32, 100_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    // Sun shining down from +Y onto a black back-wall at z = -16 (`normal = +Z` receives zero
    // direct directional light since `dot((0,0,1), (0,1,0)) == 0`), so pixels measure 100% pure
    // volumetric shaft radiance!
    let mut scene = dark_backdrop_scene();
    scene.directional_light = DirectionalLight::new(Vec3::Y, 4.0)
        .with_csm(2, 30.0)
        .with_cast_shadow(true);
    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -10.0))
        .into_camera();

    let base_shafts = LightShaftConfig::new()
        .with_intensity(1.5)
        .with_density(0.10)
        .with_max_distance(16.0)
        .with_steps(32)
        .with_anisotropy(0.0);

    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        1,
        raw_post().with_light_shafts(base_shafts),
    );
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    // Unbounded: both left (-X) and right (+X) sides accumulate bright volumetric shafts.
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let unbounded = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let unb_left = luma(avg_rgb_3x3(&unbounded, w, h, w / 6, h / 2));
    let unb_right = luma(avg_rgb_3x3(&unbounded, w, h, w * 5 / 6, h / 2));
    assert!(
        unb_left > 50.0 && unb_right > 50.0,
        "unbounded shafts should fill both halves: left={unb_left}, right={unb_right}"
    );

    // Clipped strictly to a room on the +X right side (`x in [0.8, 12.0]`):
    // rays on the left side (`cx = w / 6`, `x < -1.0`) completely miss the room AABB and must
    // contribute 0.0 shafts!
    let right_room = base_shafts.with_bounds([0.8, -6.0, -14.0], [12.0, 6.0, -1.0]);
    composer.set_config(raw_post().with_light_shafts(right_room));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let clipped = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let clip_left = avg_rgb_3x3(&clipped, w, h, w / 6, h / 2);
    let clip_right = luma(avg_rgb_3x3(&clipped, w, h, w * 5 / 6, h / 2));
    assert_eq!(
        clip_left,
        [0.0, 0.0, 0.0],
        "rays outside the room AABB must produce 0.0 shaft contribution, got {clip_left:?}"
    );
    assert!(
        clip_right > 40.0,
        "rays inside the room AABB must retain volumetric shafts, got luma {clip_right}"
    );

    // Disjoint AABB completely outside the camera frustum produces exact zero across the screen.
    let disjoint = base_shafts.with_bounds([30.0, 30.0, 30.0], [40.0, 40.0, 40.0]);
    composer.set_config(raw_post().with_light_shafts(disjoint));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let empty_rgba = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    assert_eq!(
        avg_rgb_3x3(&empty_rgba, w, h, w / 2, h / 2),
        [0.0, 0.0, 0.0],
        "disjoint AABB must produce 0.0 shaft contribution everywhere"
    );
}

#[cfg(feature = "compute")]
#[test]
fn froxel_fog_projects_stained_glass_gobo_and_clips_to_aabb_bounds() {
    let Ok(gpu) = GpuContext::headless_compute() else {
        return;
    };
    let (w, h) = (160_u32, 120_u32);
    let out = OffscreenTarget::new(
        &gpu.device,
        w,
        h,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut scene = dark_backdrop_scene();
    let gobo = scene.add_texture(split_red_blue_gobo());
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(0.0, 0.0, -8.0),
            Vec3::new(0.0, 0.0, 2.0),
            0xffffff,
            220.0,
            18.0,
            0.58,
        )
        .with_angles(0.50, 0.58)
        .with_cast_shadow(true)
        .with_gobo(gobo),
    );
    let cam = PerspectiveCamera::new(0.85, w as f32 / h as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -8.0))
        .into_camera();

    let froxel_cfg = FroxelFogConfig::new()
        .with_density(0.14)
        .with_height_falloff(0.0)
        .with_anisotropy(0.0)
        .with_max_distance(18.0)
        .with_temporal_blend(0.0)
        .with_scattering_color([1.0, 1.0, 1.0])
        .with_ambient_intensity(0.0);

    let mut composer =
        EffectComposer::with_config(&gpu.device, w, h, 1, raw_post().with_froxel_fog(froxel_cfg));
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());

    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let stained = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let left = avg_rgb_3x3(&stained, w, h, w * 3 / 8, h / 2);
    let right = avg_rgb_3x3(&stained, w, h, w * 5 / 8, h / 2);
    let (red_side, blue_side) = if left[0] >= right[0] {
        (left, right)
    } else {
        (right, left)
    };
    assert!(
        red_side[0] > 35.0 && red_side[0] > red_side[2] * 3.5,
        "froxel fog should scatter ruby-red gobo half, got {red_side:?}"
    );
    assert!(
        blue_side[2] > 35.0 && blue_side[2] > blue_side[0] * 3.5,
        "froxel fog should scatter sapphire-blue gobo half, got {blue_side:?}"
    );

    // Clip froxel fog strictly to the right half (`x in [1.2, 10.0]`): left half must drop to 0.
    let bounded = froxel_cfg.with_bounds([1.2, -6.0, -14.0], [10.0, 6.0, -1.0]);
    composer.set_config(raw_post().with_froxel_fog(bounded));
    renderer.render_with_composer(&mut composer, &gpu.device, &gpu.queue, &scene, &cam, &out);
    let clipped = out.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let clip_left = avg_rgb_3x3(&clipped, w, h, w / 6, h / 2);
    let clip_right = luma(avg_rgb_3x3(&clipped, w, h, w * 3 / 4, h / 2));
    assert_eq!(
        clip_left,
        [0.0, 0.0, 0.0],
        "froxel rays outside AABB bounds must produce 0.0 scattering, got {clip_left:?}"
    );
    assert!(
        clip_right > 15.0,
        "froxel rays inside AABB bounds must retain colored scattering, got luma {clip_right}"
    );
}
