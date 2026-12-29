//! Metal / WebGPU integration tests for world-space clipmap DDGI-lite irradiance probes
//! ([`relic_core::DynamicGiConfig`], [`relic_render::DynamicGiPass`]).
//!
//! Skips cleanly when no headless GPU adapter is available.

#![cfg(feature = "dynamic-gi")]

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, ColorHookValues, DirectionalLight, DynamicGiConfig, Mesh,
    PerspectiveCamera, PlaneGeometry, Scene, SphereGeometry, SpotLight, StandardMaterial,
};
use relic_render::{
    ColorHook, EffectComposer, EmbeddedViewport, GpuContext, GpuContextOptions, OffscreenTarget,
    PostProcessConfig, RenderPassFrame, RenderPassHook, RenderPassSetup, RenderPassStage, Renderer,
    TargetFormats, WarmBudget, wgpu,
};

fn gpu_compute() -> Option<GpuContext> {
    let opts = GpuContextOptions::new().with_compute(true);
    match GpuContext::headless_with(opts) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn patch_mean_rgb(rgba: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            sum[0] += f64::from(rgba[idx]);
            sum[1] += f64::from(rgba[idx + 1]);
            sum[2] += f64::from(rgba[idx + 2]);
            count += 1;
        }
    }
    let inv = 1.0 / (count.max(1) as f64);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

fn zero_ambient_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0x000000, 0.0))
        .with_directional_light(DirectionalLight::new(Vec3::Y, 0.0));
    scene.environment_intensity = 0.0;
    scene.studio_fill_intensity = 0.0;
    scene
}

/// Builds a room where direct sunlight ONLY hits an **off-screen** vivid crimson left wall
/// (`x = -3.8`) through a left skylight slot (`x < -2.4`), while the camera looks straight ahead
/// at `x in [-0.6, +2.0]` where an overhead roof slab completely shadows the white floor & ceiling.
fn build_offscreen_crimson_bounce_scene(gi: Option<DynamicGiConfig>) -> (Scene, Camera) {
    let mut scene = zero_ambient_scene().with_directional_light(
        DirectionalLight::new(Vec3::new(0.62, 0.78, 0.0).normalize(), 9.0)
            .with_color_hex(0xffffff)
            .with_csm(1, 22.0)
            .with_cast_shadow(true),
    );

    let white = StandardMaterial::default()
        .with_color_hex(0xf5f5f5)
        .with_roughness(0.92)
        .with_metallic(0.0);
    let crimson = StandardMaterial::default()
        .with_color_hex(0xf21628)
        .with_roughness(0.88)
        .with_metallic(0.0);

    // White floor (`y = 0`), back wall (`z = -4.0`), right wall (`x = +3.6`), and roof slab
    // (`x in [-2.2, +3.8], y = 4.0`) casting complete direct shadow across the viewed interior.
    scene.add_mesh(Mesh::new(BoxGeometry::new(8.4, 0.3, 8.4), white).with_xyz(0.0, -0.15, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(8.4, 4.4, 0.3), white).with_xyz(0.0, 2.0, -4.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 4.4, 8.4), white).with_xyz(3.6, 2.0, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(6.2, 0.35, 8.4), white).with_xyz(0.8, 4.05, 0.0));

    // Off-camera vivid crimson wall at `x = -3.8` illuminated directly through the `x < -2.3` slot.
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.35, 4.4, 8.4), crimson).with_xyz(-3.8, 2.0, 0.0));

    scene.set_dynamic_gi(gi);

    // Narrow-FOV camera at `x = 0.65, y = 1.85, z = 2.8` looking straight along `-Z`:
    // the off-screen crimson wall at `x = -3.8` lies far outside the horizontal frustum!
    let cam = PerspectiveCamera::new(0.58, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.65, 1.85, 2.8), Vec3::new(0.65, 1.85, -3.5))
        .into_camera();
    (scene, cam)
}

#[test]
fn offscreen_colored_wall_bounces_onto_shadowed_white_floor_and_ceiling() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    assert!(
        !renderer.has_dynamic_gi_pass(),
        "lazy allocation until active"
    );

    let target = OffscreenTarget::new(&gpu.device, 128, 128, renderer.formats());

    // 1. Without DDGI: shadowed white ceiling, back wall, and floor receive zero direct/ambient light.
    let (off_scene, cam) = build_offscreen_crimson_bounce_scene(Some(DynamicGiConfig::disabled()));
    renderer.render(&gpu.device, &gpu.queue, &off_scene, &cam, &target);
    assert!(
        !renderer.has_dynamic_gi_pass(),
        "disabled config allocates zero VRAM"
    );
    let off_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let floor_off = patch_mean_rgb(&off_rgba, 128, 44, 96, 84, 120);
    let ceil_off = patch_mean_rgb(&off_rgba, 128, 44, 8, 84, 30);
    assert!(
        floor_off[0] < 4.0 && ceil_off[0] < 4.0,
        "shadowed room without GI should be dark: floor={floor_off:?}, ceil={ceil_off:?}"
    );

    // 2. Single-bounce DDGI (`bounce_intensity = 0.0`): off-screen crimson wall bleeds warm red
    //    onto both the shadowed white floor and shadowed white ceiling.
    let gi_one_bounce = DynamicGiConfig::new()
        .with_grid_dims([8, 4, 6])
        .with_probe_spacing([1.05, 1.05, 1.2])
        .with_origin([-0.1, 1.9, -0.4])
        .with_follow_camera(false)
        .with_hysteresis(0.5)
        .with_irradiance_intensity(2.2)
        .with_sky_intensity(0.0)
        .with_bounce_intensity(0.0)
        .with_rays_per_probe(96);
    let (one_scene, _) = build_offscreen_crimson_bounce_scene(Some(gi_one_bounce));
    for _ in 0..4 {
        renderer.render(&gpu.device, &gpu.queue, &one_scene, &cam, &target);
    }
    assert!(renderer.has_dynamic_gi_pass());
    let stats = renderer.dynamic_gi_stats().expect("stats populated");
    assert_eq!(stats.probe_count, 8 * 4 * 6);
    let one_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let floor_one = patch_mean_rgb(&one_rgba, 128, 44, 96, 84, 120);
    let ceil_one = patch_mean_rgb(&one_rgba, 128, 44, 8, 84, 30);

    assert!(
        floor_one[0] > 35.0
            && floor_one[0] > floor_one[1] * 2.2 + 12.0
            && floor_one[0] > floor_one[2] * 2.2 + 12.0,
        "white floor must catch vivid red off-screen bounce: {floor_one:?}"
    );
    assert!(
        ceil_one[0] > 28.0 && ceil_one[0] > ceil_one[1] * 2.0 + 10.0,
        "white ceiling must catch vivid red off-screen bounce: {ceil_one:?}"
    );

    // 3. Multi-bounce DDGI (`bounce_intensity = 0.92`): white surfaces re-radiate crimson bounce
    //    deeper across the room (`x > 0.65`), lifting red energy above 1-bounce.
    let (multi_scene, _) =
        build_offscreen_crimson_bounce_scene(Some(gi_one_bounce.with_bounce_intensity(0.92)));
    renderer.reset_dynamic_gi_history();
    for _ in 0..6 {
        renderer.render(&gpu.device, &gpu.queue, &multi_scene, &cam, &target);
    }
    let multi_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let back_one = patch_mean_rgb(&one_rgba, 128, 68, 44, 112, 82);
    let back_multi = patch_mean_rgb(&multi_rgba, 128, 68, 44, 112, 82);
    assert!(
        back_multi[0] > back_one[0] + 4.0,
        "multi-bounce GI must lift secondary far-wall red luminance: 1-bounce={back_one:?}, multi={back_multi:?}"
    );
}

#[test]
fn chebyshev_moments_block_light_leak_across_thin_dividing_wall() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 160, 96, renderer.formats());

    let mut scene = zero_ambient_scene();
    let white = StandardMaterial::default()
        .with_color_hex(0xf2f2f2)
        .with_roughness(0.9)
        .with_metallic(0.0);
    let glowing_crimson = StandardMaterial::default()
        .with_color_hex(0xff1e38)
        .with_roughness(0.8)
        .with_emissive(14.0);

    // Two adjacent rooms separated by a thin `0.24 m` wall at `x = 0.0` (`[-0.12, +0.12]`),
    // while probe columns sit at `x = -2.1, -0.7, +0.7, +2.1` (`probe_spacing.x = 1.4 m`),
    // straddling the thin dividing wall!
    scene.add_mesh(Mesh::new(BoxGeometry::new(7.0, 0.3, 5.0), white).with_xyz(0.0, -0.15, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(7.0, 0.3, 5.0), white).with_xyz(0.0, 3.65, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(7.0, 3.8, 0.3), white).with_xyz(0.0, 1.8, -2.4));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.24, 3.8, 5.0), white).with_xyz(0.0, 1.8, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 3.8, 5.0), white).with_xyz(3.4, 1.8, 0.0));
    // Intense emissive crimson left wall + spotlight flooding the left room (`x < -0.12`).
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.3, 3.8, 5.0), glowing_crimson).with_xyz(-3.2, 1.8, 0.0),
    );
    scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(-0.9, 3.1, 0.8),
            Vec3::new(-3.1, 1.4, -0.6),
            0xff3040,
            60.0,
            12.0,
            0.7,
        )
        .with_cast_shadow(true),
    );

    scene.set_dynamic_gi(Some(
        DynamicGiConfig::new()
            .with_grid_dims([4, 3, 4])
            .with_probe_spacing([1.4, 1.2, 1.2])
            .with_origin([0.0, 1.6, -0.2])
            .with_follow_camera(false)
            .with_hysteresis(0.35)
            .with_irradiance_intensity(2.4)
            .with_normal_bias(0.18)
            .with_view_bias(0.16)
            .with_sky_intensity(0.0)
            .with_rays_per_probe(96),
    ));

    // Camera in front (`z = +4.2`) viewing BOTH chambers simultaneously across the `x = 0` wall:
    // left half of image (`x < 72 px`) sees the lit left room (`x in [-2.5, -0.3]`),
    // right half (`x > 88 px`) sees the sealed dark right room (`x in [+0.25, +2.5]`) right
    // next to the `0.24 m` wall!
    let cam = PerspectiveCamera::new(0.75, 160.0 / 96.0, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 1.65, 4.2), Vec3::new(0.0, 1.5, -2.0))
        .into_camera();

    for _ in 0..5 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    }
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Sample white back wall / floor on lit left side (`x = 36..68`) vs dark right side
    // immediately adjacent to the thin `0.24 m` partition wall (`x = 86..112`).
    let lit_side = patch_mean_rgb(&rgba, 160, 36, 30, 68, 72);
    let dark_near_wall = patch_mean_rgb(&rgba, 160, 86, 30, 112, 72);

    assert!(
        lit_side[0] > 55.0,
        "lit chamber white wall/floor must be strongly bounce-lit: {lit_side:?}"
    );
    assert!(
        dark_near_wall[0] <= 3.5 && dark_near_wall[0] < lit_side[0] * 0.04,
        "Chebyshev visibility must suppress thin-wall light leak: dark_near_wall={dark_near_wall:?} vs lit_side={lit_side:?}"
    );
}

#[test]
fn dynamic_light_movement_shifts_indirect_bounce_hue_and_debug_probes_render() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 128, 128, renderer.formats());

    let mut scene = zero_ambient_scene();
    let white = StandardMaterial::default()
        .with_color_hex(0xf5f5f5)
        .with_roughness(0.9);
    let vivid_red = StandardMaterial::default()
        .with_color_hex(0xf21828)
        .with_roughness(0.85);
    let vivid_blue = StandardMaterial::default()
        .with_color_hex(0x1854f5)
        .with_roughness(0.85);

    // Enclosed room with off-camera Red left wall (`x = -4.0`), off-camera Blue right wall (`x = +4.0`),
    // and white floor, ceiling, back wall, and central white sphere in view.
    scene.add_mesh(Mesh::new(PlaneGeometry::new(9.0, 9.0), white));
    scene.add_mesh(Mesh::new(BoxGeometry::new(9.0, 0.3, 9.0), white).with_xyz(0.0, 4.15, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(9.0, 4.3, 0.3), white).with_xyz(0.0, 2.0, -4.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 4.3, 9.0), vivid_red).with_xyz(-4.0, 2.0, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 4.3, 9.0), vivid_blue).with_xyz(4.0, 2.0, 0.0));
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.75, 24), white).with_xyz(0.0, 1.1, -1.5));

    let spot_idx = scene.add_spot_light(
        SpotLight::look_at(
            Vec3::new(0.0, 3.3, -0.8),
            Vec3::new(-3.95, 2.0, -1.2),
            0xffffff,
            85.0,
            14.0,
            0.48,
        )
        .with_angles(0.22, 0.48)
        .with_cast_shadow(true),
    );

    let gi_cfg = DynamicGiConfig::new()
        .with_grid_dims([7, 3, 5])
        .with_probe_spacing([1.15, 1.2, 1.3])
        .with_origin([0.0, 1.7, -0.8])
        .with_follow_camera(false)
        .with_hysteresis(0.45)
        .with_irradiance_intensity(2.4)
        .with_sky_intensity(0.0)
        .with_rays_per_probe(64);
    scene.set_dynamic_gi(Some(gi_cfg));

    let cam = PerspectiveCamera::new(0.54, 1.0, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 1.65, 3.0), Vec3::new(0.0, 1.25, -2.5))
        .into_camera();

    for _ in 0..5 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    }
    let red_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let center_when_red = patch_mean_rgb(&red_rgba, 128, 44, 44, 84, 96);
    assert!(
        center_when_red[0] > center_when_red[2] + 20.0,
        "aiming spotlight at red wall must bounce red onto central white receiver: {center_when_red:?}"
    );

    // Swing spotlight over to the off-screen Blue wall (`x = +3.95`) and step temporal convergence!
    if let Some(spot) = scene.spot_lights_mut().get_mut(spot_idx) {
        spot.direction = (Vec3::new(3.95, 2.0, -1.2) - spot.position).normalize();
    }
    for _ in 0..8 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    }
    let blue_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let center_when_blue = patch_mean_rgb(&blue_rgba, 128, 44, 44, 84, 96);
    assert!(
        center_when_blue[2] > center_when_blue[0] + 20.0,
        "swinging spotlight to blue wall must shift bounce to blue: {center_when_blue:?}"
    );

    // Turn on 3D `debug_probes` spheres and verify instanced draw call & visible pixels!
    let base_draws = renderer.stats().draw_calls;
    scene.set_dynamic_gi(Some(
        gi_cfg.with_debug_probes(true).with_debug_probe_radius(0.24),
    ));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    assert_eq!(
        renderer.stats().draw_calls,
        base_draws + 1,
        "3D debug probes must add exactly 1 hardware-instanced draw call"
    );
    let probes_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let max_diff = blue_rgba
        .iter()
        .zip(&probes_rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff > 20,
        "instanced debug probe spheres must render visibly into the frame (max_diff={max_diff})"
    );
}

#[test]
fn follow_camera_and_downlevel_cpu_fallback_execute_cleanly() {
    // 1. Test `follow_camera = true` across large camera translations on the compute path.
    if let Some(gpu) = gpu_compute() {
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let target = OffscreenTarget::new(&gpu.device, 96, 96, renderer.formats());
        let (mut scene, _) = build_offscreen_crimson_bounce_scene(Some(
            DynamicGiConfig::new()
                .with_grid_dims([6, 3, 6])
                .with_probe_spacing([1.2, 1.2, 1.2])
                .with_follow_camera(true)
                .with_rays_per_probe(32),
        ));
        for step in 0..4 {
            let x = step as f32 * 1.45;
            let cam = PerspectiveCamera::new(0.6, 1.0, 0.1, 40.0)
                .look_at(Vec3::new(x, 1.7, 2.6), Vec3::new(x, 1.5, -3.0))
                .into_camera();
            scene.time = step as f32 * 0.1;
            renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        }
        let stats = renderer.dynamic_gi_stats().expect("stats present");
        assert_eq!(stats.probe_count, 6 * 3 * 6);
        assert!(stats.used_gpu_compute);
    }

    // 2. Force downlevel non-compute limits (`max_storage_buffers_per_shader_stage = 0`) to exercise
    //    the graceful CPU probe fallback path on Metal without panicking!
    let Ok(base) = GpuContext::headless() else {
        return;
    };
    let mut downlevel =
        wgpu::Limits::downlevel_webgl2_defaults().using_resolution(base.adapter.limits());
    downlevel.max_storage_buffers_per_shader_stage = 0;
    let Ok((cpu_device, cpu_queue)) =
        pollster::block_on(base.adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ddgi-webgl2-fallback-device"),
            required_features: wgpu::Features::empty(),
            required_limits: downlevel,
            ..Default::default()
        }))
    else {
        return;
    };
    let mut cpu_renderer = Renderer::new(&cpu_device, TargetFormats::default());
    let cpu_target = OffscreenTarget::new(&cpu_device, 96, 96, cpu_renderer.formats());
    let (cpu_scene, cam) = build_offscreen_crimson_bounce_scene(Some(
        DynamicGiConfig::new()
            .with_grid_dims([6, 3, 5])
            .with_probe_spacing([1.25, 1.2, 1.4])
            .with_origin([-0.1, 1.9, -0.4])
            .with_follow_camera(false)
            .with_irradiance_intensity(2.2)
            .with_sky_intensity(0.0)
            .with_rays_per_probe(48),
    ));
    for _ in 0..2 {
        cpu_renderer.render(&cpu_device, &cpu_queue, &cpu_scene, &cam, &cpu_target);
    }
    let cpu_stats = cpu_renderer.dynamic_gi_stats().expect("cpu fallback stats");
    assert!(
        !cpu_stats.used_gpu_compute,
        "must take CPU fallback when storage buffers = 0"
    );
    let cpu_rgba = cpu_target
        .read_rgba(&cpu_device, &cpu_queue)
        .expect("cpu fallback readback");
    let floor_cpu = patch_mean_rgb(&cpu_rgba, 96, 30, 70, 66, 90);
    assert!(
        floor_cpu[0] > 20.0 && floor_cpu[0] > floor_cpu[2] * 2.0 + 8.0,
        "CPU fallback must also deliver colored off-screen crimson bounce: {floor_cpu:?}"
    );
}

struct CountingHdrHook {
    encodes: Arc<AtomicU32>,
    pipeline: Option<wgpu::RenderPipeline>,
}

impl RenderPassHook for CountingHdrHook {
    fn label(&self) -> &'static str {
        "ddgi-test-hdr-hook"
    }

    fn build(&mut self, device: &wgpu::Device, setup: &RenderPassSetup<'_>) {
        let src = "
@group(0) @binding(0) var hdr_in: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i / 2u) * 4.0 - 1.0, f32(i % 2u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(hdr_in, vec2<i32>(at.xy), 0);
    return vec4<f32>(c.rgb, 1.0);
}
";
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ddgi-test-hdr-hook"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ddgi-test-hdr-hook-pl"),
            bind_group_layouts: &[Some(setup.input_layout)],
            immediate_size: 0,
        });
        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ddgi-test-hdr-hook-pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(setup.color_format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            }),
        );
    }

    fn reads_depth(&self) -> bool {
        false
    }

    fn encode(&mut self, frame: &mut RenderPassFrame<'_>) {
        self.encodes.fetch_add(1, Ordering::Relaxed);
        if let Some(pipe) = &self.pipeline {
            let mut pass = frame.begin();
            pass.set_pipeline(pipe);
            pass.draw(0..3, 0..1);
        }
    }
}

#[test]
fn color_hook_render_pass_hook_and_warm_scene_preserve_contracts() {
    let Some(gpu) = gpu_compute() else { return };

    let gi_cfg = DynamicGiConfig::new()
        .with_grid_dims([6, 3, 5])
        .with_probe_spacing([1.2, 1.2, 1.4])
        .with_origin([-0.1, 1.9, -0.4])
        .with_follow_camera(false)
        .with_hysteresis(0.0)
        .with_irradiance_intensity(2.2)
        .with_sky_intensity(0.0)
        .with_debug_probes(true)
        .with_debug_probe_radius(0.18)
        .with_rays_per_probe(48);
    let (plain_scene, cam) = build_offscreen_crimson_bounce_scene(Some(gi_cfg));

    // 1. Identity `ColorHook` matches unhooked within <= 1 LSB; green-only filter `ColorHook`
    //    suppresses red/blue across both DDGI bounce composite and debug probe spheres.
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 96, 96, renderer.formats());
    renderer.render(&gpu.device, &gpu.queue, &plain_scene, &cam, &target);
    let unhooked = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let id_hook =
        ColorHook::new("fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }")
            .expect("valid identity hook");
    renderer.set_color_hook(Some(id_hook));
    let hooked_scene = plain_scene
        .clone()
        .with_color_hook_values(ColorHookValues::EMPTY);
    renderer.reset_dynamic_gi_history();
    renderer.render(&gpu.device, &gpu.queue, &hooked_scene, &cam, &target);
    let identity_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let max_diff = unhooked
        .iter()
        .zip(&identity_rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "identity ColorHook must preserve DDGI output within 1 LSB (max_diff={max_diff})"
    );

    let green_only_hook = ColorHook::new(
        "fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
            return rgb * color_hook_data.values[0].rgb;
        }",
    )
    .expect("valid filter hook");
    renderer.set_color_hook(Some(green_only_hook));
    let filtered_scene = plain_scene
        .clone()
        .with_color_hook_values(ColorHookValues::new([[0.0, 1.0, 0.0, 0.0]]));
    renderer.render(&gpu.device, &gpu.queue, &filtered_scene, &cam, &target);
    let filtered_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let red_sum: u64 = filtered_rgba.iter().step_by(4).map(|&r| u64::from(r)).sum();
    assert_eq!(
        red_sum, 0,
        "ColorHook filtering out red must zero red channel across DDGI"
    );

    // 2. `EmbeddedViewport` with `warm_scene` + HDR `EffectComposer` + `RenderPassHook` executes cleanly.
    let encodes = Arc::new(AtomicU32::new(0));
    let single_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let mut viewport = EmbeddedViewport::with_formats_and_post(
        &gpu.device,
        single_formats,
        Some(PostProcessConfig::default()),
    );
    viewport.renderer_mut().set_color_hook(Some(
        ColorHook::new("fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> { return rgb; }")
            .expect("hook"),
    ));
    let _pass_id = viewport.add_render_pass(
        RenderPassStage::BeforeTaa,
        CountingHdrHook {
            encodes: Arc::clone(&encodes),
            pipeline: None,
        },
    );
    let warm = viewport.warm_scene(
        &gpu.device,
        &gpu.queue,
        &hooked_scene,
        WarmBudget::unlimited(),
    );
    assert_eq!(
        warm.remaining, 0,
        "warm_scene with unlimited budget must leave 0 remaining"
    );
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    viewport.encode_frame(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &hooked_scene,
        &cam,
        128,
        96,
        single_formats.color,
    );
    gpu.queue.submit([encoder.finish()]);
    assert_eq!(
        encodes.load(Ordering::Relaxed),
        1,
        "RenderPassHook must execute alongside DDGI in EmbeddedViewport"
    );
}

/// Water that glass shows is drawn in a pass of its own, before the one that all else blends in.
#[cfg(feature = "water")]
#[test]
fn indirect_light_is_laid_on_once_whether_glass_shows_the_water_or_not() {
    use relic_core::{PhysicalMaterial, Water, WaterSurface};

    let Some(gpu) = gpu_compute() else { return };
    let gi = DynamicGiConfig::new()
        .with_grid_dims([8, 4, 6])
        .with_probe_spacing([1.05, 1.05, 1.2])
        .with_origin([-0.1, 1.9, -0.4])
        .with_follow_camera(false)
        .with_irradiance_intensity(1.2)
        .with_sky_intensity(0.0)
        .with_rays_per_probe(64);
    let render = |gi: DynamicGiConfig, behind_glass: bool| {
        let (mut scene, cam) = build_offscreen_crimson_bounce_scene(Some(gi));
        let pool = WaterSurface::lake().with_behind_glass(behind_glass);
        scene.add_water(
            Water::new(6.0, 2.0)
                .with_surface(pool)
                .with_position(Vec3::new(0.6, 1.0, -2.5)),
        );
        let glass = PhysicalMaterial::refractive_glass(0xffffff, 1.0, 0.04)
            .with_thickness(0.1)
            .with_clearcoat(0.0, 0.08)
            .with_rim(0.0);
        let pane = BoxGeometry::new(0.7, 1.4, 0.1);
        scene.add_mesh(Mesh::new(pane, glass).with_xyz(1.3, 1.6, -1.0));
        let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
        let target = OffscreenTarget::new(&gpu.device, 128, 128, renderer.formats());
        for _ in 0..3 {
            renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        }
        let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
        // The back wall beside the pane, the water beside it, and the wall through it.
        [(10, 34, 70, 84), (10, 95, 70, 104), (90, 46, 112, 80)]
            .map(|(x0, y0, x1, y1)| patch_mean_rgb(&rgba, 128, x0, y0, x1, y1)[0])
    };
    let dark = render(DynamicGiConfig::disabled(), true);
    let (apart, shown) = (render(gi, false), render(gi, true));
    eprintln!("wall, water, wall through glass: {dark:?} dark, {apart:?}, behind glass {shown:?}");
    assert!(
        (dark[0] + 20.0..200.0).contains(&apart[0]),
        "indirect light shows and has room to double: {apart:?}, was {dark:?}"
    );
    for i in [0, 1] {
        assert!(
            (shown[i] - apart[i]).abs() < 1.0,
            "{shown:?} against {apart:?}"
        );
    }
    assert!(
        shown[2] > dark[2] + 20.0 && shown[2] < 1.1 * shown[0],
        "the glass shows the wall as lit as it is: {shown:?}"
    );
}

#[test]
fn metal_gpu_timings_report_dynamic_gi_pass_latency() {
    let opts = GpuContextOptions::new()
        .with_compute(true)
        .with_gpu_timings(true);
    let Ok(gpu) = GpuContext::headless_with(opts) else {
        return;
    };

    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let mut renderer = Renderer::new(&gpu.device, formats);
    let timings_supported = renderer.set_detailed_gpu_timings(&gpu.queue, true)
        || renderer.set_gpu_timings(&gpu.queue, true);
    let mut composer =
        EffectComposer::with_config(&gpu.device, 1600, 900, 1, PostProcessConfig::default());
    let target = OffscreenTarget::new(&gpu.device, 1600, 900, formats);

    // Benchmark 320 probes (`10 × 4 × 8`) × 64 spherical Fibonacci rays = 20,480 rays/frame at 1600×900!
    let (mut scene, cam) = build_offscreen_crimson_bounce_scene(Some(
        DynamicGiConfig::new()
            .with_grid_dims([10, 4, 8])
            .with_probe_spacing([1.3, 1.3, 1.3])
            .with_origin([0.0, 2.0, -0.5])
            .with_follow_camera(false)
            .with_rays_per_probe(64),
    ));

    for i in 0..10 {
        scene.time = i as f32 * (1.0 / 60.0);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &target,
        );
        if i >= 4 {
            target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("benchmark readback");
        }
    }

    if timings_supported && let Some(timings) = renderer.gpu_timings() {
        eprintln!(
            "[DDGI Metal Benchmark 1600x900, 320 probes x 64 rays] passes={:?}, total={:.3} ms",
            timings.passes(),
            timings.total_ms()
        );
        let ms = timings
            .pass_ms("dynamic gi")
            .or_else(|| timings.pass_ms("ddgi:trace"))
            .expect("dynamic gi timestamp pass recorded");
        assert!(
            ms.is_finite() && (0.0..25.0).contains(&ms),
            "unexpected dynamic gi GPU ms: {ms}"
        );
    }
}

#[test]
fn buried_and_wall_embedded_probes_relocate_or_deactivate_without_corner_scallops() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 160, 120, renderer.formats());

    // Place probe lattice planes deliberately INSIDE the back wall (`z = -4.0`), right wall
    // (`x = +3.6`), left crimson wall (`x = -3.8`), and a thick solid pillar (`2.2 x 2.2 x 2.2 m`
    // off-screen block where deep interior probes cannot escape within `0.44 * spacing` and must
    // auto-classify as inactive rather than bleeding black scallops).
    let gi_embedded = DynamicGiConfig::new()
        .with_grid_dims([7, 4, 5])
        .with_probe_spacing([1.24, 1.30, 1.35])
        .with_origin([-0.10, 1.95, -1.30])
        .with_follow_camera(false)
        .with_hysteresis(0.0)
        .with_irradiance_intensity(2.3)
        .with_sky_intensity(0.0)
        .with_bounce_intensity(0.85)
        .with_rays_per_probe(64);
    let (mut scene, cam) = build_offscreen_crimson_bounce_scene(Some(gi_embedded));
    let white = StandardMaterial::default()
        .with_color_hex(0xf2eee6)
        .with_roughness(0.90);
    // Add an off-camera thick solid masonry block on the far right (`[+1.4, +3.6]`) completely
    // burying interior probes so un-escapable probes auto-classify as inactive (`0` weight).
    scene.add_mesh(Mesh::new(BoxGeometry::new(2.2, 2.2, 2.2), white).with_xyz(2.5, 1.1, 1.8));
    // Add cool-blue ambient to exercise dual-illuminant receiver albedo deconvolution.
    scene.ambient_light = AmbientLight::new(0x22304a, 0.05);

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Back-wall / floor junction right along the `z = -4.0` wall where `iz = 0` (`z = -4.00`)
    // probes were originally embedded inside the wall: must stay smoothly crimson-lit across the
    // probe plane with zero dark scallop collapse!
    let mid_wall = patch_mean_rgb(&rgba, 160, 56, 52, 104, 72);
    let wall_floor_corner = patch_mean_rgb(&rgba, 160, 56, 80, 104, 94);
    assert!(
        wall_floor_corner[0] > 16.0
            && wall_floor_corner[0] >= mid_wall[0] * 0.85
            && wall_floor_corner[0] > wall_floor_corner[2] * 4.5,
        "wall-embedded probes must relocate/deactivate without dark corner scallops or cool-blue ambient washout: corner={wall_floor_corner:?}, mid={mid_wall:?}"
    );
}

#[test]
fn lumen_lite_specular_and_contact_gi_enhance_indirect_lighting() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 128, 128, renderer.formats());

    let gi_base = DynamicGiConfig::new()
        .with_grid_dims([6, 3, 5])
        .with_probe_spacing([1.25, 1.25, 1.25])
        .with_origin([0.0, 1.8, -1.0])
        .with_follow_camera(false)
        .with_hysteresis(0.0)
        .with_irradiance_intensity(2.0)
        .with_sky_intensity(0.0)
        .with_rays_per_probe(64);
    let (mut scene, cam) = build_offscreen_crimson_bounce_scene(Some(gi_base));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let base_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    scene.set_dynamic_gi(Some(gi_base.with_lumen_lite()));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let lumen_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    let diff_sum: u64 = base_rgba
        .iter()
        .zip(&lumen_rgba)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    assert!(
        diff_sum > 2_000,
        "Lumen-lite specular + contact GI must measurably alter indirect lighting (diff_sum={diff_sum})"
    );
    let lumen_center = patch_mean_rgb(&lumen_rgba, 128, 44, 44, 84, 84);
    assert!(
        lumen_center[0] > lumen_center[2] + 10.0,
        "Lumen-lite composite must preserve warm crimson bounce coloration: {lumen_center:?}"
    );
}

#[test]
fn gdf_sphere_tracing_produces_bounce_and_dfao() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 128, 128, renderer.formats());

    let gi_cfg = DynamicGiConfig::new()
        .with_grid_dims([8, 4, 6])
        .with_probe_spacing([1.05, 1.05, 1.2])
        .with_origin([-0.1, 1.9, -0.4])
        .with_follow_camera(false)
        .with_hysteresis(0.0)
        .with_irradiance_intensity(2.2)
        .with_sky_intensity(0.0)
        .with_bounce_intensity(0.85)
        .with_rays_per_probe(64)
        .with_lumen_lite();
    let (mut scene, cam) = build_offscreen_crimson_bounce_scene(Some(gi_cfg));

    // Place a tall matte white corner pillar right next to the back wall (`z = -3.45`) to create a
    // tight geometric crevice where 3D GDF Distance Field AO measurably darkens the crease!
    let white = StandardMaterial::default()
        .with_color_hex(0xf2f2f2)
        .with_roughness(0.92);
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.8, 4.0, 0.7), white).with_xyz(0.55, 2.0, -3.50));

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let stats = renderer.dynamic_gi_stats().expect("stats present");
    assert!(
        stats.used_gdf_sphere_trace,
        "compute path must activate 3D GDF sphere-tracing"
    );
    assert!(
        stats.gdf_dirty_voxels > 0 && stats.surface_cache_entries > 0,
        "frame 0 must populate GDF voxels and surface cache entries: {stats:?}"
    );
    let rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let open_wall = patch_mean_rgb(&rgba, 128, 16, 48, 40, 74);
    // Sample actual pillar-back-wall / floor crease (`side_r` & `floor_c`), not the flat front face.
    let pillar_crease = patch_mean_rgb(&rgba, 128, 72, 48, 82, 74);
    let floor_crease = patch_mean_rgb(&rgba, 128, 54, 108, 68, 126);
    assert!(
        open_wall[0] > 30.0 && open_wall[0] > open_wall[2] * 2.0,
        "GDF sphere-traced scene must bounce vivid red onto open back wall: {open_wall:?}"
    );
    assert!(
        pillar_crease[0] < open_wall[0] * 0.90 && floor_crease[0] < open_wall[0] * 0.85,
        "GDF DFAO + contact GI should darken tight pillar-wall and floor creases relative to open wall: side={pillar_crease:?}, floor={floor_crease:?}, open={open_wall:?}"
    );

    // Second static frame with zero scene changes must update 0 dirty GDF voxels (incremental!).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let stats2 = renderer.dynamic_gi_stats().expect("stats f1");
    assert_eq!(
        stats2.gdf_dirty_voxels, 0,
        "unchanged static scene must skip dirty GDF voxel rebuilds: {stats2:?}"
    );
}

#[test]
fn two_bounce_occluded_alcove_receives_surface_cache_feedback() {
    let Some(gpu) = gpu_compute() else { return };
    let mut renderer = Renderer::new(&gpu.device, TargetFormats::default());
    let target = OffscreenTarget::new(&gpu.device, 128, 128, renderer.formats());

    // Construct a 2-bounce L-shaped corridor/alcove:
    // - Bright sunlit vivid-crimson wall at `x = -3.8` (`A`) gets direct light.
    // - An opaque dividing baffle wall (`x = 0.0, z in [-4.0, -0.4]`) blocks direct line-of-sight
    //   from the far-right inner alcove (`x in [+0.4, +3.6], z = -3.8`, `C`) to wall `A`!
    // - Wall `B` (the front/opposite wall at `z = +2.4` and ceiling) sees `A` AND illuminates `C`.
    // Therefore, `C` receives 0 direct light AND virtually 0 1-bounce light from `A`, and relies
    // on true 2-bounce Surface Cache feedback (`bounce_intensity = 0.88`)!
    let build_alcove = |bounce: f32| {
        let mut scene = zero_ambient_scene().with_directional_light(
            DirectionalLight::new(Vec3::new(0.62, 0.78, 0.0).normalize(), 11.0)
                .with_color_hex(0xffffff)
                .with_csm(1, 24.0)
                .with_cast_shadow(true),
        );
        let white = StandardMaterial::default()
            .with_color_hex(0xf5f5f5)
            .with_roughness(0.92);
        let crimson = StandardMaterial::default()
            .with_color_hex(0xf51424)
            .with_roughness(0.88);
        // Floor, ceiling, back wall, right wall, front bounce wall (`B`).
        scene
            .add_mesh(Mesh::new(BoxGeometry::new(8.6, 0.3, 8.0), white).with_xyz(0.0, -0.15, -0.6));
        scene.add_mesh(Mesh::new(BoxGeometry::new(6.2, 0.3, 8.0), white).with_xyz(0.9, 4.05, -0.6));
        scene.add_mesh(Mesh::new(BoxGeometry::new(8.6, 4.4, 0.3), white).with_xyz(0.0, 2.0, -4.2));
        scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 4.4, 8.0), white).with_xyz(3.8, 2.0, -0.6));
        scene.add_mesh(Mesh::new(BoxGeometry::new(8.6, 4.4, 0.3), white).with_xyz(0.0, 2.0, 3.0));
        // Sunlit crimson wall `A` at `x = -3.8`.
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(0.35, 4.4, 8.0), crimson).with_xyz(-3.8, 2.0, -0.6),
        );
        // Opaque vertical baffle sealing alcove `C` (`x > 0.2, z < -0.2`) from wall `A`.
        scene.add_mesh(Mesh::new(BoxGeometry::new(0.3, 4.2, 4.2), white).with_xyz(0.1, 2.0, -2.1));

        scene.set_dynamic_gi(Some(
            DynamicGiConfig::new()
                .with_grid_dims([8, 4, 7])
                .with_probe_spacing([1.05, 1.05, 1.05])
                .with_origin([0.0, 1.9, -0.6])
                .with_follow_camera(false)
                .with_hysteresis(0.35)
                .with_irradiance_intensity(2.6)
                .with_sky_intensity(0.0)
                .with_bounce_intensity(bounce)
                .with_rays_per_probe(96),
        ));
        let cam = PerspectiveCamera::new(0.65, 1.0, 0.1, 30.0)
            .look_at(Vec3::new(1.9, 1.8, 2.2), Vec3::new(2.0, 1.7, -3.8))
            .into_camera();
        (scene, cam)
    };

    let (scene_1b, cam) = build_alcove(0.0);
    renderer.reset_dynamic_gi_history();
    for _ in 0..4 {
        renderer.render(&gpu.device, &gpu.queue, &scene_1b, &cam, &target);
    }
    let rgba_1b = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("1-bounce rgba");
    let alcove_1b = patch_mean_rgb(&rgba_1b, 128, 36, 40, 96, 92);

    let (scene_2b, _) = build_alcove(0.88);
    renderer.reset_dynamic_gi_history();
    for _ in 0..6 {
        renderer.render(&gpu.device, &gpu.queue, &scene_2b, &cam, &target);
    }
    let rgba_2b = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("2-bounce rgba");
    let alcove_2b = patch_mean_rgb(&rgba_2b, 128, 36, 40, 96, 92);

    println!("[two_bounce_alcove] 1-bounce={alcove_1b:?} multi-bounce={alcove_2b:?}");
    assert!(
        alcove_2b[0] > alcove_1b[0] + 5.0,
        "multi-bounce surface-cache feedback must illuminate 2-bounce occluded alcove more brightly than 1-bounce: 1b={alcove_1b:?} vs 2b={alcove_2b:?}"
    );
}
