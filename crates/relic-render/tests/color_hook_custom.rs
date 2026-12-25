//! GPU tests for a renderer's [`ColorHook`] in custom shaders, and in the splats, GPU particles
//! and cloth that a caller draws in the renderer's scene pass.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    Camera, ColorHookValues, GaussianSplat, GaussianSplatCloud, Mesh, OrthographicCamera,
    PlaneGeometry, Scene, ShaderMaterial, SplatTransparencyMode,
};
use relic_render::{
    ColorHook, EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, SplatPass,
    TargetFormats,
};

const SIZE: u32 = 128;

/// Where the grey copy of an object stands, and the coloured one. No axis is the same in both
/// directions, so that a mirrored world position is a wrong one.
const GREY: Vec3 = Vec3::new(-0.5, 0.0, 0.4);
const COLOURED: Vec3 = Vec3::new(0.5, 0.0, -0.4);

/// Grey outside the sphere `values[0]`. Reads the colour only through `at`, so that a wrong world
/// position shows.
const REGION: &str = "
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let sphere = color_hook_data.values[0];
    return vec4<f32>(step(distance(p, sphere.xyz), sphere.w));
}
fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    return mix(vec3<f32>(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722))), rgb, at.x);
}";
const IDENTITY: &str = "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }";

fn hook(wgsl: &str) -> Option<ColorHook> {
    Some(ColorHook::new(wgsl).expect("a valid hook"))
}

/// The sphere of [`REGION`], around [`COLOURED`].
fn region() -> ColorHookValues {
    ColorHookValues::new([COLOURED.extend(0.45).to_array()])
}

fn gpu() -> Option<GpuContext> {
    #[cfg(feature = "compute")]
    let gpu = GpuContext::headless_compute();
    #[cfg(not(feature = "compute"))]
    let gpu = GpuContext::headless();
    match gpu {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Looks straight down at the `x, z` square from `-1` to `1`, from six units above it.
fn camera() -> Camera {
    OrthographicCamera::new(1.0, 1.0, 0.1, 25.0).look_at_with_up(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

#[derive(PartialEq)]
struct Frame(Vec<u8>);

impl Frame {
    fn read(gpu: &GpuContext, target: &OffscreenTarget) -> Self {
        Self(target.read_rgba(&gpu.device, &gpu.queue).expect("readback"))
    }

    fn pixels(&self) -> &[[u8; 4]] {
        self.0.as_chunks::<4>().0
    }

    /// Colour at the projection of the world point `point`.
    fn at(&self, camera: &Camera, point: Vec3) -> [u8; 3] {
        let [x, y] = camera
            .project_to_screen(point, SIZE as f32, SIZE as f32)
            .expect("the point is on screen");
        let [r, g, b, _] = self.pixels()[(y as u32 * SIZE + x as u32) as usize];
        [r, g, b]
    }

    /// The largest difference of any channel.
    fn most_difference(&self, other: &Self) -> u8 {
        let pairs = self.0.iter().zip(&other.0);
        pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
    }
}

/// How far a colour is off grey.
fn spread([r, g, b]: [u8; 3]) -> u8 {
    r.max(g).max(b) - r.min(g).min(b)
}

/// Asserts that `hooked` is `plain`, but grey around [`GREY`].
fn assert_grey_outside(what: &str, camera: &Camera, plain: &Frame, hooked: &Frame) {
    assert_region(what, camera, [GREY, COLOURED], plain, hooked);
}

/// [`assert_grey_outside`] for other points.
fn assert_region(
    what: &str,
    camera: &Camera,
    [outside, inside]: [Vec3; 2],
    plain: &Frame,
    hooked: &Frame,
) {
    let before = plain.at(camera, outside);
    assert!(spread(before) > 40, "{what}: {before:?} without a hook");
    let grey = hooked.at(camera, outside);
    assert!(
        spread(grey) <= 2 && grey[1] > 8,
        "{what}: {grey:?} outside the region"
    );
    let (shown, own) = (hooked.at(camera, inside), plain.at(camera, inside));
    let off = shown.iter().zip(own).map(|(a, b)| a.abs_diff(b)).max();
    assert!(
        spread(own) > 40 && off <= Some(1),
        "{what}: {shown:?} inside the region for {own:?}"
    );
}

const FRAGMENT_WGSL: &str = "
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.7, 0.03, 0.02, 1.0);
}";

/// Only names that the prelude does not have, so the world position has to be rebuilt.
macro_rules! full_wgsl {
    ($fragment:literal) => {
        concat!(
            "
struct RelicScene {
    view_proj: mat4x4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>,
    camera_pos: vec4<f32>, fog_color: vec4<f32>, fog_params: vec4<f32>, time: vec4<f32>,
};
struct RelicModel { world: mat4x4<f32>, normal_mat: mat4x4<f32>, custom: array<vec4<f32>, 16> };
@group(0) @binding(0) var<uniform> scene: RelicScene;
@group(1) @binding(0) var<uniform> model: RelicModel;
@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return scene.view_proj * model.world * vec4<f32>(pos, 1.0);
}
",
            $fragment
        )
    };
}

const FULL_WGSL: &str = full_wgsl!(
    "@fragment
fn fs_main(@builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return vec4<f32>(0.7, 0.03, select(0.7, 0.02, front), 1.0);
}"
);

const STRUCT_WGSL: &str = full_wgsl!(
    "struct Painted { @builtin(frag_depth) depth: f32, @location(0) color: vec4<f32> };
@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> Painted {
    return Painted(at.z, vec4<f32>(0.7, 0.03, 0.02, 1.0));
}"
);

/// A tile with `material` at [`GREY`] and one at [`COLOURED`].
fn tiles(material: &ShaderMaterial) -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    for at in [GREY, COLOURED] {
        let tile = Mesh::from_shader(PlaneGeometry::new(0.6, 0.6), material.clone());
        scene.add_mesh(tile.with_position(at));
    }
    scene
}

/// How a frame leaves the renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Output {
    /// As [`Renderer::render`] draws by default.
    Display,
    /// Exposed and tone-mapped in the shaders, as a headset draws.
    Direct,
    /// Linear radiance into an [`EffectComposer`].
    Composer,
}

/// Draws `scene` with `output` once per hook, in one renderer.
fn render<const N: usize>(
    gpu: &GpuContext,
    scene: &Scene,
    output: Output,
    hooks: [Option<ColorHook>; N],
) -> [Frame; N] {
    let formats = TargetFormats::default();
    let config = PostProcessConfig::new()
        .without_ssao()
        .without_bloom()
        .without_fxaa();
    let mut composer =
        EffectComposer::with_config(&gpu.device, SIZE, SIZE, formats.samples, config);
    let composed = output == Output::Composer;
    let scene_formats = if composed {
        composer.hdr_formats()
    } else {
        formats
    };
    let mut renderer = Renderer::new(&gpu.device, scene_formats);
    if output == Output::Direct {
        renderer.set_direct_exposure(0.9);
    }
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, formats);
    hooks.map(|hook| {
        renderer.set_color_hook(hook);
        let (device, queue) = (&gpu.device, &gpu.queue);
        if composed {
            renderer.render_with_composer(&mut composer, device, queue, scene, &camera(), &target);
        } else {
            renderer.render(device, queue, scene, &camera(), &target);
        }
        Frame::read(gpu, &target)
    })
}

#[test]
fn custom_shaders_are_grey_outside_a_region_without_knowing_about_it() {
    let Some(gpu) = gpu() else { return };
    for (what, material) in [
        (
            "fragment shader",
            ShaderMaterial::from_fragment(FRAGMENT_WGSL),
        ),
        ("full shader", ShaderMaterial::new(FULL_WGSL)),
        ("depth writer", ShaderMaterial::new(STRUCT_WGSL)),
    ] {
        let scene = tiles(&material).with_color_hook_values(region());
        for output in [Output::Display, Output::Direct, Output::Composer] {
            let hooks = [None, hook(REGION), hook(IDENTITY), None];
            let [plain, region, identity, removed] = render(&gpu, &scene, output, hooks);
            let what = format!("{what}, {output:?}");
            assert_grey_outside(&what, &camera(), &plain, &region);
            assert!(identity.most_difference(&plain) <= 1, "{what}: identity");
            assert!(removed == plain, "{what}: removed");

            // The hook leaves a scene without values alone.
            let mut scene = scene.clone();
            scene.set_color_hook_values(None);
            let [off] = render(&gpu, &scene, output, [hook(REGION)]);
            assert!(off.most_difference(&plain) <= 1, "{what}: no values");
        }
    }
}

fn empty(values: Option<ColorHookValues>) -> Scene {
    let mut scene = Scene::new().with_background(0x000000);
    scene.set_color_hook_values(values);
    scene
}

/// Draws an empty scene with `values`, and in its scene pass what `record` draws with the hook of
/// `renderer`.
#[cfg(feature = "compute")]
fn draw_in(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    values: Option<ColorHookValues>,
    camera: &Camera,
    record: impl FnOnce(&mut relic_render::wgpu::RenderPass<'_>),
) -> Frame {
    let scene = empty(values);
    let target = OffscreenTarget::new(&gpu.device, SIZE, SIZE, renderer.formats());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into_with_custom_draws(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &scene,
        camera,
        &target,
        |_, pass| record(pass),
    );
    gpu.queue.submit([encoder.finish()]);
    Frame::read(gpu, &target)
}

/// Runs `draw` with the hooks that a caller goes through: none, one with a region, the same one of
/// another renderer, one that changes nothing, and none again. `draw` hands the renderer's hook to
/// its pass and draws.
fn check_caller_drawn(
    gpu: &GpuContext,
    what: &str,
    camera: &Camera,
    mut draw: impl FnMut(&mut Renderer, Option<ColorHookValues>) -> Frame,
) {
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let plain = draw(&mut renderer, Some(region()));
    renderer.set_color_hook(hook(REGION));
    let hooked = draw(&mut renderer, Some(region()));
    assert_grey_outside(what, camera, &plain, &hooked);
    let off = draw(&mut renderer, None);
    assert!(off.most_difference(&plain) <= 1, "{what}: no values");

    // Its block is another buffer, and the first renderer's still holds no values.
    let mut second = Renderer::new(&gpu.device, TargetFormats::default());
    second.set_color_hook(hook(REGION));
    let hooked = draw(&mut second, Some(region()));
    assert_grey_outside(&format!("{what}, second renderer"), camera, &plain, &hooked);

    renderer.set_color_hook(hook(IDENTITY));
    let identity = draw(&mut renderer, Some(region()));
    assert!(identity.most_difference(&plain) <= 1, "{what}: identity");
    renderer.set_color_hook(None);
    let removed = draw(&mut renderer, Some(region()));
    assert!(removed == plain, "{what}: removed");
}

#[test]
fn splats_are_grey_outside_a_region_sorted_and_order_independent() {
    let Some(gpu) = gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let formats = TargetFormats::single_sample();
    let camera = camera();
    let splat = |at: Vec3| {
        GaussianSplat::new(at, Vec3::splat(0.12), Quat::IDENTITY)
            .with_color([0.7, 0.03, 0.02])
            .with_opacity(1.0)
    };
    // In model space, a metre away from where the transform puts them.
    let shift = Vec3::new(0.3, 0.2, 1.0);
    let cloud = GaussianSplatCloud::from_splats(vec![splat(GREY - shift), splat(COLOURED - shift)]);
    for mode in [
        SplatTransparencyMode::Sorted,
        SplatTransparencyMode::WeightedOit,
    ] {
        let mut splats = SplatPass::new(device, formats);
        // Made before any hook, as a caller keeps them.
        let oit = splats.create_oit_targets(device, SIZE, SIZE);
        let mut mesh = splats
            .upload(device, queue, &cloud)
            .expect("upload splats")
            .with_transform(Mat4::from_translation(shift))
            .with_transparency_mode(mode);
        let sorted = mode == SplatTransparencyMode::Sorted;
        check_caller_drawn(&gpu, &format!("{mode:?}"), &camera, |renderer, values| {
            splats.set_color_hook(device, renderer.color_hook_binding());
            let target = OffscreenTarget::new(device, SIZE, SIZE, formats);
            let mut encoder = device.create_command_encoder(&Default::default());
            splats.prepare(queue, &mut encoder, &mut mesh, &camera, [SIZE as f32; 2]);
            let empty = empty(values);
            renderer.encode_into_with_custom_draws(
                device,
                queue,
                &mut encoder,
                &empty,
                &camera,
                &target,
                |_, pass| {
                    if sorted {
                        splats.draw(pass, &mesh);
                    }
                },
            );
            if !sorted {
                splats.encode_oit_to_target(&mut encoder, &target, &oit, &[&mesh]);
            }
            queue.submit([encoder.finish()]);
            Frame::read(&gpu, &target)
        });
    }
}

#[cfg(feature = "compute")]
mod compute {
    use relic_core::glam::Vec2;
    use relic_core::{AmbientCube, IrradianceVolume};
    use relic_render::{
        ClothParams, ClothPins, GpuParticleParams, GpuParticleSystem, GpuSimParticle,
        GpuSpringCloth, TaaConfig,
    };

    use super::*;

    /// One particle at [`GREY`] and one at [`COLOURED`].
    fn particles(gpu: &GpuContext, formats: TargetFormats) -> Option<GpuParticleSystem> {
        let params = GpuParticleParams::new();
        let size = params.point_size;
        let mut particles = GpuParticleSystem::try_new(&gpu.device, formats, 2, params)?;
        particles.params_mut().point_size = size * 8.0;
        let at = |at| GpuSimParticle::new(at, 10.0, Vec3::ZERO, size, [0.7, 0.03, 0.02, 1.0]);
        let data = [at(GREY), at(COLOURED)].map(|p| [p.pos_life, p.vel_size, p.color]);
        let bytes: Vec<u8> = data
            .as_flattened()
            .as_flattened()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        gpu.queue
            .write_buffer(particles.particle_buffer(), 0, &bytes);
        particles.set_active_count(2);
        Some(particles)
    }

    fn cloth(gpu: &GpuContext, formats: TargetFormats) -> Option<GpuSpringCloth> {
        let (size, pins) = (Vec2::splat(1.8), ClothPins::default());
        let params = ClothParams::new();
        GpuSpringCloth::try_new(&gpu.device, formats, 8, 8, size, pins, params)
    }

    /// [`camera`] from the front.
    fn front() -> Camera {
        OrthographicCamera::new(1.0, 1.0, 0.1, 25.0)
            .look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO)
            .into_camera()
    }

    #[test]
    fn gpu_particles_are_grey_outside_a_region_with_and_without_probes() {
        let Some(gpu) = gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let Some(mut particles) = particles(&gpu, TargetFormats::default()) else {
            return;
        };
        let volume = IrradianceVolume::from_fn(Vec3::splat(-1.0), Vec3::ONE, [2; 3], |_| {
            AmbientCube::uniform([0.8; 3])
        });
        particles.set_irradiance_volume(queue, Some(&volume));
        for (probe_light, additive) in [(false, false), (false, true), (true, false), (true, true)]
        {
            particles.params_mut().probe_light = probe_light;
            particles.params_mut().additive = additive;
            let what = format!("particles, probes {probe_light}, additive {additive}");
            check_caller_drawn(&gpu, &what, &camera(), |renderer, values| {
                particles.set_color_hook(device, renderer.color_hook_binding());
                draw_in(&gpu, renderer, values, &camera(), |pass| {
                    particles.draw(queue, pass, &camera());
                })
            });
        }
    }

    #[test]
    fn cloth_is_grey_outside_a_region() {
        let Some(gpu) = gpu() else { return };
        let Some(mut cloth) = cloth(&gpu, TargetFormats::default()) else {
            return;
        };
        // The cloth hangs in the x, y plane.
        let front = front();
        let turned = |p: Vec3| Vec3::new(p.x, -p.z, 0.0);
        let region = ColorHookValues::new([turned(COLOURED).extend(0.45).to_array()]);
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let mut draw = |code: Option<ColorHook>| {
            renderer.set_color_hook(code);
            cloth.set_color_hook(&gpu.device, renderer.color_hook_binding());
            draw_in(&gpu, &mut renderer, Some(region), &front, |pass| {
                cloth.draw(&gpu.queue, pass, &front);
            })
        };
        let plain = draw(None);
        let points = [turned(GREY), turned(COLOURED)];
        assert_region("cloth", &front, points, &plain, &draw(hook(REGION)));
        assert!(draw(hook(IDENTITY)).most_difference(&plain) <= 1);
        assert!(draw(None) == plain, "removed");
    }

    /// The TAA mask shares the shader and layout of the picture, so its draws need the hook too. One
    /// kind at a time: the hook that one binds would serve the other.
    #[test]
    fn the_taa_mask_of_particles_and_cloth_is_the_same_with_a_hook() {
        let Some(gpu) = gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let config = PostProcessConfig::new()
            .without_ssao()
            .without_bloom()
            .without_fxaa()
            .with_taa(TaaConfig::new());
        let output = OffscreenTarget::new(device, SIZE, SIZE, TargetFormats::single_sample());
        let mut scene = Scene::new().with_background(0x303030);
        scene.set_color_hook_values(Some(region()));
        let shown = |only_cloth: bool, code: Option<ColorHook>| {
            let camera = if only_cloth { front() } else { camera() };
            let mut composer = EffectComposer::with_config(device, SIZE, SIZE, 1, config);
            let formats = composer.hdr_formats();
            let mut renderer = Renderer::new(device, formats);
            renderer.set_color_hook(code);
            let (mut particles, mut cloth) = (particles(&gpu, formats)?, cloth(&gpu, formats)?);
            particles.set_color_hook(device, renderer.color_hook_binding());
            cloth.set_color_hook(device, renderer.color_hook_binding());
            for _ in 0..3 {
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.encode_with_composer_and_reactive_draws(
                    &mut composer,
                    device,
                    queue,
                    &mut encoder,
                    &scene,
                    &camera,
                    &output,
                    |_, pass| match only_cloth {
                        true => cloth.draw(queue, pass, &camera),
                        false => particles.draw(queue, pass, &camera),
                    },
                    |_, pass| {
                        if only_cloth {
                            cloth.draw_taa_mask(queue, pass, &camera);
                            return true;
                        }
                        particles.draw_taa_mask(queue, pass, &camera)
                    },
                );
                queue.submit([encoder.finish()]);
            }
            Some(Frame::read(&gpu, &output))
        };
        for only_cloth in [false, true] {
            let (Some(plain), Some(identity)) =
                (shown(only_cloth, None), shown(only_cloth, hook(IDENTITY)))
            else {
                return;
            };
            assert!(
                plain
                    .pixels()
                    .iter()
                    .any(|&[r, g, b, _]| spread([r, g, b]) > 40)
            );
            assert!(identity.most_difference(&plain) <= 1, "cloth: {only_cloth}");
        }
    }
}

#[cfg(feature = "xr")]
mod multiview {
    use relic_core::{XrPose, XrStereoViews};
    use relic_render::{
        GpuContextOptions, StereoMultiviewAttachments, supports_multiview_samples, wgpu,
    };

    use super::*;

    /// The two layers of `texture`.
    fn read_layers(gpu: &GpuContext, texture: &wgpu::Texture) -> [Frame; 2] {
        let bytes_per_row = SIZE * 4;
        assert_eq!(bytes_per_row % 256, 0, "a row needs no padding");
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("color-hook-readback"),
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
            texture.size(),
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

    /// A headset's frame: both eyes in one pass, with and without exposure in the shaders.
    #[test]
    fn both_eyes_of_a_multiview_frame_are_grey_outside_a_region() {
        let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_multiview(true))
        else {
            return;
        };
        if !supports_multiview_samples(&gpu.device, 2) {
            eprintln!("skipping GPU test: no multisampled multiview");
            return;
        }
        let (device, queue) = (&gpu.device, &gpu.queue);
        let formats = TargetFormats {
            samples: 2,
            ..TargetFormats::default()
        };
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color-hook-eyes"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = color.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let attachments = StereoMultiviewAttachments::new(device, SIZE, SIZE, formats);
        // Three metres above the floor, looking straight down with -Z at the top. The eyes are
        // far apart, so a position rebuilt with the other eye's matrix would miss the region.
        let down = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let pose = XrPose::new(Vec3::new(0.0, 3.0, 0.0), down);
        let views = XrStereoViews::from_head_pose(pose, 0.8, 0.9, 1.0);
        let eyes = [views.left_camera(), views.right_camera()];

        for (what, material, exposure) in [
            (
                "fragment",
                ShaderMaterial::from_fragment(FRAGMENT_WGSL),
                0.0,
            ),
            (
                "fragment",
                ShaderMaterial::from_fragment(FRAGMENT_WGSL),
                0.9,
            ),
            ("full", ShaderMaterial::new(FULL_WGSL), 0.0),
            ("full", ShaderMaterial::new(FULL_WGSL), 0.9),
            ("depth writer", ShaderMaterial::new(STRUCT_WGSL), 0.0),
            ("depth writer", ShaderMaterial::new(STRUCT_WGSL), 0.9),
        ] {
            let scene = tiles(&material).with_color_hook_values(region());
            let mut renderer = Renderer::new(device, formats);
            if exposure > 0.0 {
                renderer.set_direct_exposure(exposure);
            }
            assert!(renderer.can_encode_stereo_multiview(device, &scene));
            let mut draw = |code: Option<ColorHook>| {
                renderer.set_color_hook(code);
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.encode_stereo_multiview_into(
                    device,
                    queue,
                    &mut encoder,
                    &scene,
                    &views,
                    attachments.target(&view),
                );
                queue.submit([encoder.finish()]);
                read_layers(&gpu, &color)
            };
            let (plain, region) = (draw(None), draw(hook(REGION)));
            let identity = draw(hook(IDENTITY));
            for (eye, camera) in eyes.iter().enumerate() {
                let what = format!("{what}, exposure {exposure}, eye {eye}");
                assert_grey_outside(&what, camera, &plain[eye], &region[eye]);
                assert!(identity[eye].most_difference(&plain[eye]) <= 1, "{what}");
            }
        }
    }
}

#[test]
fn a_hook_beyond_half_float_range_leaves_the_pixels_around_a_splat_alone() {
    let Some(gpu) = gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let formats = TargetFormats {
        samples: 4,
        ..TargetFormats::default()
    };
    let mut renderer = Renderer::new(device, formats);
    renderer.set_color_hook(hook(
        "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb * 1.0e9; }",
    ));
    let mut scene = Scene::new();
    // A scene without values has no hook.
    scene.set_color_hook_values(Some(ColorHookValues::new([[0.0; 4]])));
    let target = OffscreenTarget::new(device, SIZE, SIZE, formats);
    let camera = camera();
    let sigma = 0.2;
    let cloud = GaussianSplatCloud::from_splats(vec![
        GaussianSplat::new(Vec3::ZERO, Vec3::splat(sigma), Quat::IDENTITY)
            .with_color([1.0e-4; 3])
            .with_opacity(1.0),
    ]);
    let mut splats = SplatPass::new(device, formats);
    let mut mesh = splats.upload(device, queue, &cloud).expect("upload splats");
    // Encoding a frame uploads the hook's block.
    queue.submit([renderer.encode(device, queue, &scene, &camera, &target)]);
    let mut encoder = device.create_command_encoder(&Default::default());
    splats.set_color_hook(device, renderer.color_hook_binding());
    splats.prepare(queue, &mut encoder, &mut mesh, &camera, [SIZE as f32; 2]);
    let backdrop = relic_render::wgpu::Color {
        r: 0.1,
        g: 0.3,
        b: 0.6,
        a: 1.0,
    };
    splats.draw(&mut target.begin(&mut encoder, backdrop), &mesh);
    queue.submit([encoder.finish()]);
    let frame = Frame::read(&gpu, &target);
    let corner = frame.pixels()[0];
    assert!(corner[2] > corner[0], "the backdrop shows: {corner:?}");
    let center = frame.pixels()[((SIZE / 2) * SIZE + SIZE / 2) as usize];
    assert_eq!(center, [255; 4], "the hook brightens the splat");
    // The view is two units wide, and a splat ends at three standard deviations.
    let reach = 3.0 * sigma * SIZE as f32 / 2.0 + 1.5;
    for (i, pixel) in frame.pixels().iter().enumerate() {
        let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
        let from_center = |v: u32| v as f32 + 0.5 - SIZE as f32 / 2.0;
        if from_center(x).hypot(from_center(y)) > reach {
            assert_eq!(*pixel, corner, "pixel {x}, {y} outside the splat");
        }
    }
}
