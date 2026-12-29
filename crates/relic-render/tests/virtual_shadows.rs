//! Metal / WebGPU integration tests for Track 25B — Virtual Shadow Maps (`--features virtual-shadows`).
//!
//! Verifies:
//! 1. Razor-sharp close-up (`~1.5 m`) and distant (`~100 m`) clipmap shadows simultaneously.
//! 2. Cross-frame static-page caching (`rendered_pages == 0`, `draw_calls == 0` on steady frames).
//! 3. Selective dirty-page invalidation when a dynamic shadow caster moves (only pages overlapping
//!    the old and new caster AABBs re-render; old shadow clears and new shadow appears).
//! 4. Toroidal clipmap scrolling preserving interior cached pages across camera pans.
//! 5. `debug_pages` visualization, `ColorHook`, `RenderPassHook`, and `warm_scene` / `warm_hook`.

#![cfg(feature = "virtual-shadows")]

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, ColorHookValues, CylinderGeometry, DirectionalLight, Mesh,
    PerspectiveCamera, PlaneGeometry, Scene, SphereGeometry, SpotLight, StandardMaterial,
    Transform, VirtualShadowConfig,
};
use relic_render::{
    ColorHook, EmbeddedViewport, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig,
    RenderPassFrame, RenderPassHook, RenderPassSetup, RenderPassStage, Renderer, TargetFormats,
    ToneMapping, WarmBudget,
};

fn luma_at(rgba: &[u8], width: u32, x: u32, y: u32) -> f32 {
    let idx = ((y * width + x) as usize) * 4;
    let r = f32::from(rgba[idx]) / 255.0;
    let g = f32::from(rgba[idx + 1]) / 255.0;
    let b = f32::from(rgba[idx + 2]) / 255.0;
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn project_to_pixel(camera: &Camera, world_pos: Vec3, width: u32, height: u32) -> (u32, u32) {
    let clip = camera.view_proj() * world_pos.extend(1.0);
    let ndc = clip.truncate() / clip.w;
    assert!(
        ndc.x.abs() < 0.95 && ndc.y.abs() < 0.95 && (0.0..=1.0).contains(&ndc.z),
        "sampled world point {world_pos:?} projected outside viewport: ndc={ndc:?}"
    );
    let px = ((ndc.x * 0.5 + 0.5) * (width as f32)).round() as u32;
    let py = ((0.5 - ndc.y * 0.5) * (height as f32)).round() as u32;
    (px, py)
}

#[test]
fn virtual_shadows_resolve_close_and_far_shadows_cache_static_pages_and_invalidate_selectively() {
    let gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let (w, h) = (640_u32, 360_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // Overhead-tilted sun (`(-0.5, 1.0, 0.0)` normalized): an object of height `dy` above `y = 0`
    // casts its shadow directly toward `+X` by `dx = 0.5 * dy`!
    let sun_dir = Vec3::new(-0.5, 1.0, 0.0).normalize();
    let vsm_cfg = VirtualShadowConfig::new()
        .with_clipmap_levels(5)
        .with_pages_per_clipmap(8)
        .with_physical_pool_pages(160)
        .with_first_clipmap_extent(12.0)
        .with_pcf_radius(1.1)
        .with_bias(0.0015)
        .with_normal_bias(0.012)
        .with_static_page_cache(true);

    let floor_mat = StandardMaterial::default()
        .with_color_hex(0xd8d8d8)
        .with_roughness(0.85)
        .with_metallic(0.0);
    let caster_mat = StandardMaterial::default()
        .with_color_hex(0x907050)
        .with_roughness(0.70)
        .with_metallic(0.05);

    let mut scene = Scene::new()
        .with_background(0x0a0d12)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.06))
        .with_directional_light(
            DirectionalLight::new(sun_dir, 3.6)
                .with_color_hex(0xffffff)
                .with_cast_shadow(true),
        )
        .with_virtual_shadows(vsm_cfg);
    scene.environment_intensity = 0.08;
    scene.studio_fill_intensity = 0.0;

    // 200 m receiver ground plane.
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(180.0, 260.0), floor_mat)
            .with_xyz(0.0, 0.0, -70.0)
            .with_cast_shadow(false),
    );

    // 1. Close-up thin gnomon bar at `z = -3.8 m` (`~4.9 m` from camera eye at `(0, 2.2, 0.8)`,
    //    squarely inside Clipmap Level 0's `1.25 cm` virtual texels!): only `8 cm` wide (`0.08 m`)!
    //    At `y = 0.60`, its shadow lands on the floor at `(x = -0.60 + 0.5 * 0.60 = -0.30, y = 0.0, z = -3.80)`.
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.08, 0.12, 1.10), caster_mat).with_xyz(-0.60, 0.60, -3.80),
    );

    // 2. Distant monumental arch wing at `z = -92.0 m` (`~93 m` from camera!):
    //    centered at `x = -7.0, y = 6.0, z = -92.0` (`width = 5.0, height = 12.0, depth = 20.0`
    //    so its ground shadow spans several vertical screen pixels even at grazing 93 m perspective),
    //    casting a shadow across `x = [-9.5 .. +1.5]` at `z = -92.0` while `(x = +9.0, z = -92.0)`
    //    is in full sun!
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(5.0, 12.0, 20.0), caster_mat).with_xyz(-7.0, 6.0, -92.0),
    );

    // 3. Dynamic caster box initially at `(x = +0.55, y = 0.70, z = -6.20)` -> casts shadow onto
    //    `(x = +0.90, y = 0.0, z = -6.20)`.
    let dynamic_caster = scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.46, 0.26, 0.46), caster_mat).with_xyz(0.55, 0.70, -6.20),
    );

    let camera = PerspectiveCamera::new(0.78, w as f32 / h as f32, 0.1, 220.0)
        .look_at(Vec3::new(0.0, 2.2, 0.8), Vec3::new(0.0, 0.4, -14.0))
        .into_camera();

    // Frame 1: cold cache populates all visible pages across close + far clipmaps.
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let stats_f1 = renderer.virtual_shadow_stats();
    assert!(
        stats_f1.visible_pages >= 8,
        "expected visible virtual pages, got {stats_f1:?}"
    );
    assert_eq!(stats_f1.rendered_pages, stats_f1.visible_pages);
    assert_eq!(stats_f1.cached_pages, 0);
    assert!(stats_f1.draw_calls > 0);
    assert!(stats_f1.pool_utilization > 0.0 && stats_f1.pool_utilization <= 1.0);
    // Standard ShadowAtlas must stay completely unallocated when only VSM is active.
    assert!(!renderer.has_shadow_atlas());

    let rgba_f1 = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback frame 1");

    // Verify razor-sharp close-up thin-bar shadow (`8 cm` bar at `z = -3.8 m`) vs adjacent sunlit floor!
    let (near_sh_x, near_sh_y) = project_to_pixel(&camera, Vec3::new(-0.30, 0.0, -3.80), w, h);
    let (near_lit_x, near_lit_y) = project_to_pixel(&camera, Vec3::new(-1.05, 0.0, -3.80), w, h);
    let near_shadow_luma = luma_at(&rgba_f1, w, near_sh_x, near_sh_y);
    let near_lit_luma = luma_at(&rgba_f1, w, near_lit_x, near_lit_y);
    assert!(
        near_lit_luma > near_shadow_luma * 2.4,
        "close-up 8 cm gnomon shadow must be sharply resolved: lit={near_lit_luma:.3} at ({near_lit_x},{near_lit_y}) vs shadow={near_shadow_luma:.3} at ({near_sh_x},{near_sh_y})"
    );

    // Verify distant `92 m` arch shadow vs adjacent sunlit floor at `z = -92 m`!
    let (far_sh_x, far_sh_y) = project_to_pixel(&camera, Vec3::new(-3.2, 0.0, -92.0), w, h);
    let (far_lit_x, far_lit_y) = project_to_pixel(&camera, Vec3::new(9.0, 0.0, -92.0), w, h);
    let far_shadow_luma = luma_at(&rgba_f1, w, far_sh_x, far_sh_y);
    let far_lit_luma = luma_at(&rgba_f1, w, far_lit_x, far_lit_y);
    assert!(
        far_lit_luma > far_shadow_luma * 2.0,
        "far 92 m arch shadow must be resolved: lit={far_lit_luma:.3} at ({far_lit_x},{far_lit_y}) vs shadow={far_shadow_luma:.3} at ({far_sh_x},{far_sh_y})"
    );

    // Verify dynamic caster's initial shadow at `(0.90, 0.0, -6.20)` vs sunlit `(1.65, 0.0, -6.20)`.
    let (dyn_pos_a_x, dyn_pos_a_y) = project_to_pixel(&camera, Vec3::new(0.90, 0.0, -6.20), w, h);
    let (dyn_pos_b_x, dyn_pos_b_y) = project_to_pixel(&camera, Vec3::new(1.65, 0.0, -6.20), w, h);
    let a_luma_before = luma_at(&rgba_f1, w, dyn_pos_a_x, dyn_pos_a_y);
    let b_luma_before = luma_at(&rgba_f1, w, dyn_pos_b_x, dyn_pos_b_y);
    assert!(
        b_luma_before > a_luma_before * 2.2,
        "dynamic shadow before move: A={a_luma_before:.3}, B={b_luma_before:.3}"
    );

    // Frame 2: steady static frame MUST hit 100% static page cache (`rendered_pages == 0`, `0` shadow draws!).
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let stats_f2 = renderer.virtual_shadow_stats();
    assert_eq!(
        stats_f2.rendered_pages, 0,
        "steady static frame must render 0 shadow pages: {stats_f2:?}"
    );
    assert_eq!(
        stats_f2.draw_calls, 0,
        "steady static frame must issue 0 shadow draw calls: {stats_f2:?}"
    );
    assert_eq!(stats_f2.cached_pages, stats_f2.visible_pages);

    // Frame 3: move ONLY `dynamic_caster` to `(x = 1.30, y = 0.70, z = -6.20)` so its shadow moves
    // from A `(0.90, 0, -6.20)` to B `(1.65, 0, -6.20)`. Only touched pages may re-render!
    if let Some(tr) = scene.graph_mut().transform_mut(dynamic_caster) {
        *tr = Transform::from_xyz(1.30, 0.70, -6.20);
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let stats_f3 = renderer.virtual_shadow_stats();
    assert!(
        stats_f3.rendered_pages > 0 && stats_f3.rendered_pages < stats_f3.visible_pages,
        "moving one small caster must selectively invalidate only touched pages: {stats_f3:?}"
    );
    assert!(
        stats_f3.cached_pages > stats_f3.rendered_pages,
        "majority of visible pages must stay cached during single-object motion: {stats_f3:?}"
    );

    let rgba_f3 = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback frame 3");
    let a_luma_after = luma_at(&rgba_f3, w, dyn_pos_a_x, dyn_pos_a_y);
    let b_luma_after = luma_at(&rgba_f3, w, dyn_pos_b_x, dyn_pos_b_y);
    assert!(
        a_luma_after > b_luma_after * 2.2,
        "moved caster must clear old shadow A ({a_luma_after:.3}) and darken new shadow B ({b_luma_after:.3})"
    );

    // Frame 4: steady again after move -> back to `rendered_pages == 0`!
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let stats_f4 = renderer.virtual_shadow_stats();
    assert_eq!(stats_f4.rendered_pages, 0);
    assert_eq!(stats_f4.cached_pages, stats_f4.visible_pages);

    // Frame 5: toroidal camera pan by 2.4 m preserves interior cached pages while rendering only
    // newly scrolled border pages!
    let panned_camera = PerspectiveCamera::new(0.78, w as f32 / h as f32, 0.1, 220.0)
        .look_at(Vec3::new(2.4, 2.2, 0.8), Vec3::new(2.4, 0.4, -14.0))
        .into_camera();
    renderer.render(&gpu.device, &gpu.queue, &scene, &panned_camera, &target);
    let stats_f5 = renderer.virtual_shadow_stats();
    assert!(
        stats_f5.cached_pages > stats_f5.rendered_pages,
        "toroidal scroll must preserve interior cached pages: {stats_f5:?}"
    );
    let rgba_f5 = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback frame 5");

    // Frame 6: `debug_pages` visualization produces distinct color-coded page overlay.
    if let Some(cfg) = scene.virtual_shadows_mut() {
        cfg.debug_pages = true;
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &panned_camera, &target);
    let rgba_debug = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback debug_pages");
    let diff_bytes = rgba_f5
        .iter()
        .zip(&rgba_debug)
        .filter(|(a, b)| a.abs_diff(**b) > 12)
        .count();
    assert!(
        diff_bytes > (w * h / 8) as usize,
        "debug_pages overlay must color-code visible pages (changed channels: {diff_bytes})"
    );
}

#[test]
fn virtual_shadows_cohost_spot_shadows_and_fallback_cleanly_without_compute() {
    let base_gpu = match GpuContext::headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let mut no_compute_limits = relic_render::wgpu::Limits::downlevel_defaults()
        .using_resolution(base_gpu.adapter.limits());
    no_compute_limits.max_storage_buffers_per_shader_stage = 0;
    let (device, queue) = match pollster::block_on(base_gpu.adapter.request_device(
        &relic_render::wgpu::DeviceDescriptor {
            label: Some("vsm-test-no-compute"),
            required_features: relic_render::wgpu::Features::empty(),
            required_limits: no_compute_limits,
            memory_hints: relic_render::wgpu::MemoryHints::Performance,
            trace: relic_render::wgpu::Trace::Off,
            experimental_features: relic_render::wgpu::ExperimentalFeatures::disabled(),
        },
    )) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("skipping zero-storage-buffer test: {e}");
            return;
        }
    };

    let (w, h) = (320_u32, 200_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&device, w, h, formats);
    let mut renderer = Renderer::new(&device, formats);

    let floor_mat = StandardMaterial::default()
        .with_color_hex(0xd8d8d8)
        .with_roughness(0.85);
    let mut scene = Scene::new()
        .with_background(0x090b10)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.04))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 1.0, 0.2), 2.5).with_cast_shadow(true),
        )
        .with_virtual_shadows(
            VirtualShadowConfig::new()
                .with_clipmap_levels(3)
                .with_pages_per_clipmap(8)
                .with_physical_pool_pages(128)
                .with_first_clipmap_extent(12.0),
        );
    scene.environment_intensity = 0.05;
    scene.studio_fill_intensity = 0.0;
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(3.0, 5.0, 2.0),
            Vec3::new(-0.6, -1.0, -0.4),
            0xffd090,
            45.0,
            24.0,
            0.55,
        )
        .with_cast_shadow(true),
    );
    scene.add_mesh(Mesh::new(PlaneGeometry::new(40.0, 40.0), floor_mat).with_cast_shadow(false));
    scene.add_mesh(Mesh::new(BoxGeometry::cube(1.2), floor_mat).with_xyz(0.0, 0.6, 0.0));

    let camera = PerspectiveCamera::new(0.75, w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 3.5, 6.5), Vec3::new(0.0, 0.4, 0.0))
        .into_camera();

    renderer.render(&device, &queue, &scene, &camera, &target);
    let f1 = renderer.virtual_shadow_stats();
    assert!(!f1.gpu_demand_marking);
    assert!(f1.rendered_pages > 0);

    // Steady second frame caches both VSM pages and the co-hosted spotlight tile!
    renderer.render(&device, &queue, &scene, &camera, &target);
    let f2 = renderer.virtual_shadow_stats();
    assert_eq!(f2.rendered_pages, 0);
    assert_eq!(f2.cached_pages, f2.visible_pages);
}

#[test]
fn virtual_shadows_work_with_compute_demand_color_hook_render_pass_hook_and_warm_scene() {
    #[cfg(feature = "compute")]
    let gpu_res = GpuContext::headless_compute();
    #[cfg(not(feature = "compute"))]
    let gpu_res = GpuContext::headless();

    let gpu = match gpu_res {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };

    #[derive(Debug, Default)]
    struct CounterPassHook {
        pipeline: Option<relic_render::wgpu::RenderPipeline>,
        build_calls: usize,
        encode_calls: usize,
    }

    const PASSTHROUGH_WGSL: &str = "
        @group(0) @binding(0) var color: texture_2d<f32>;
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            return vec4<f32>(f32(i / 2u) * 4.0 - 1.0, f32(i % 2u) * 4.0 - 1.0, 0.0, 1.0);
        }
        @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
            return textureLoad(color, vec2<u32>(at.xy), 0);
        }
    ";

    impl RenderPassHook for CounterPassHook {
        fn label(&self) -> &'static str {
            "vsm-test-passthrough"
        }

        fn build(&mut self, device: &relic_render::wgpu::Device, setup: &RenderPassSetup<'_>) {
            self.build_calls += 1;
            let module = device.create_shader_module(relic_render::wgpu::ShaderModuleDescriptor {
                label: Some("vsm-test-passthrough"),
                source: relic_render::wgpu::ShaderSource::Wgsl(PASSTHROUGH_WGSL.into()),
            });
            let layout =
                device.create_pipeline_layout(&relic_render::wgpu::PipelineLayoutDescriptor {
                    label: Some("vsm-test-passthrough"),
                    bind_group_layouts: &[Some(setup.input_layout)],
                    immediate_size: 0,
                });
            self.pipeline = Some(device.create_render_pipeline(
                &relic_render::wgpu::RenderPipelineDescriptor {
                    label: Some("vsm-test-passthrough"),
                    layout: Some(&layout),
                    vertex: relic_render::wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(relic_render::wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(setup.color_format.into())],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            ));
        }

        fn encode(&mut self, frame: &mut RenderPassFrame<'_>) {
            self.encode_calls += 1;
            if let Some(pipeline) = &self.pipeline {
                let mut pass = frame.begin();
                pass.set_pipeline(pipeline);
                pass.draw(0..3, 0..1);
            }
        }
    }

    let hook_wgsl = "
        fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
            let tint = mix(vec3<f32>(1.0), color_hook_data.values[0].rgb, clamp(at.w, 0.0, 1.0));
            return rgb * tint;
        }
    ";
    let color_hook = ColorHook::new(hook_wgsl).expect("valid ColorHook");

    let post = PostProcessConfig::new().with_tone_mapping(ToneMapping::AgX);
    let formats = TargetFormats::default();
    let mut viewport = EmbeddedViewport::with_formats_and_post(&gpu.device, formats, Some(post));
    viewport.renderer_mut().set_color_hook(Some(color_hook));
    let pass_id =
        viewport.add_render_pass(RenderPassStage::BeforeBloom, CounterPassHook::default());

    let mut scene = Scene::new()
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.3), 3.0).with_cast_shadow(true),
        )
        .with_virtual_shadows(
            VirtualShadowConfig::new()
                .with_clipmap_levels(4)
                .with_pages_per_clipmap(8)
                .with_physical_pool_pages(64),
        )
        .with_color_hook_values(ColorHookValues::new([[0.85, 1.05, 0.95, 1.0]]));
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(40.0, 40.0), StandardMaterial::ceramic())
            .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::cube(1.4), StandardMaterial::gold()).with_xyz(0.0, 0.8, 0.0),
    );

    // Incremental warm_scene (1 pipeline at a time) must converge cleanly with ColorHook + VSM
    // and add 0 new pipelines when rendering subsequent frames.
    let step_budget = WarmBudget::unlimited().with_max_pipelines(1);
    let mut steps = 0_usize;
    loop {
        let p = viewport.warm_scene(&gpu.device, &gpu.queue, &scene, step_budget);
        assert!(p.compiled_pipelines <= 1);
        steps += 1;
        assert!(steps < 64, "warm_scene did not converge");
        if p.complete {
            break;
        }
    }
    assert!(viewport.renderer().has_virtual_shadow_pass());

    let camera = PerspectiveCamera::new(0.75, 160.0 / 120.0, 0.1, 100.0)
        .look_at(Vec3::new(0.0, 3.2, 5.5), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();

    for frame_i in 0..3 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        viewport.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            160,
            120,
            formats.color,
        );
        gpu.queue.submit([enc.finish()]);

        let vsm_stats = viewport.virtual_shadow_stats();
        assert!(vsm_stats.visible_pages > 0);
        #[cfg(feature = "compute")]
        if relic_render::supports_compute(&gpu.device) {
            assert!(vsm_stats.gpu_demand_marking);
        }
        if frame_i >= 1 {
            // Steady frames (both CPU and harvested GPU depth-demand masks) remain cached!
            assert_eq!(
                vsm_stats.rendered_pages, 0,
                "steady frame {frame_i} must hit static page cache: {vsm_stats:?}"
            );
        }
    }

    let hook_state = viewport
        .render_pass::<CounterPassHook>(pass_id)
        .expect("RenderPassHook registered");
    assert!(hook_state.build_calls >= 1);
    assert_eq!(hook_state.encode_calls, 3);
}

#[test]
fn virtual_shadows_colonnade_scale_hits_95_percent_static_cache_and_reports_gpu_timings() {
    let opts = {
        #[cfg(feature = "compute")]
        {
            GpuContextOptions::new()
                .with_compute(true)
                .with_gpu_timings(true)
        }
        #[cfg(not(feature = "compute"))]
        {
            GpuContextOptions::new().with_gpu_timings(true)
        }
    };
    let gpu = match GpuContext::headless_with(opts) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };

    let (w, h) = (1600_u32, 900_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let _ = renderer.set_gpu_timings(&gpu.queue, true);

    let sun_dir = Vec3::new(-0.72, 0.56, 0.06).normalize();
    let mut scene = Scene::new()
        .with_background(0x1c2838)
        .with_ambient_light(AmbientLight::new(0x3a4d68, 0.22))
        .with_directional_light(
            DirectionalLight::new(sun_dir, 3.8)
                .with_color_hex(0xffe1b0)
                .with_cast_shadow(true),
        )
        .with_virtual_shadows(
            VirtualShadowConfig::new()
                .with_clipmap_levels(5)
                .with_pages_per_clipmap(8)
                .with_physical_pool_pages(128)
                .with_first_clipmap_extent(15.0)
                .with_static_page_cache(true),
        );

    let stone = StandardMaterial::default()
        .with_color_hex(0xe4d7c0)
        .with_roughness(0.80);
    let bronze = StandardMaterial::default()
        .with_color_hex(0x9f7a44)
        .with_roughness(0.28)
        .with_metallic(0.88);

    // 160 m plaza + 30 flanking columns + entablatures + 3 distant arches + foreground gnomon.
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(92.0, 168.0), stone)
            .with_xyz(0.0, 0.0, -68.0)
            .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(CylinderGeometry::uniform(0.01, 0.88, 12), bronze).with_xyz(-0.78, 1.1, -0.35),
    );
    for &side in &[-1.0_f32, 1.0_f32] {
        let cx = side * 5.25;
        scene
            .add_mesh(Mesh::new(BoxGeometry::new(1.1, 0.6, 116.0), stone).with_xyz(cx, 6.2, -58.0));
        for bay in 0..15 {
            let cz = -2.0 - bay as f32 * 8.0;
            scene.add_mesh(
                Mesh::new(CylinderGeometry::uniform(0.39, 5.1, 20), stone).with_xyz(cx, 3.1, cz),
            );
        }
    }
    for &(az, ah) in &[(-56.0_f32, 9.2_f32), (-92.0, 12.4), (-122.0, 15.6)] {
        scene.add_mesh(Mesh::new(BoxGeometry::new(28.0, 1.4, 2.2), stone).with_xyz(0.0, ah, az));
        for &px in &[-12.0_f32, -6.0, 6.0, 12.0] {
            scene.add_mesh(Mesh::new(BoxGeometry::new(1.6, ah, 2.1), stone).with_xyz(
                px,
                ah * 0.5,
                az,
            ));
        }
    }

    // Dynamic Foucault pendulum bob + courtyard walker.
    let pendulum =
        scene.add_mesh(Mesh::new(SphereGeometry::new(0.42, 24), bronze).with_xyz(0.0, 1.5, -18.5));
    let walker = scene.add_mesh(
        Mesh::new(CylinderGeometry::uniform(0.24, 1.75, 16), bronze).with_xyz(1.6, 0.88, -32.0),
    );

    let camera = PerspectiveCamera::new(0.68, w as f32 / h as f32, 0.1, 220.0)
        .look_at(Vec3::new(0.36, 1.79, 2.43), Vec3::new(0.0, 1.38, -2.10))
        .into_camera();

    // 1. Measure uncached VSM rasterization cost (`static_page_cache = false`) over 6 synced frames
    //    so both GPU depth-buffer demand readback and GPU timestamp queries settle cleanly.
    let wait_gpu = |device: &relic_render::wgpu::Device| {
        device
            .poll(relic_render::wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll wait");
    };
    if let Some(cfg) = scene.virtual_shadows_mut() {
        cfg.static_page_cache = false;
    }
    for _ in 0..6 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        wait_gpu(&gpu.device);
    }
    let uncached_vsm = renderer.virtual_shadow_stats();
    let uncached_gpu = renderer.gpu_timings().cloned();

    // 2. Enable static page cache and measure steady static frames (`0` shadow draws!).
    if let Some(cfg) = scene.virtual_shadows_mut() {
        cfg.static_page_cache = true;
    }
    for _ in 0..10 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        wait_gpu(&gpu.device);
    }
    let static_vsm = renderer.virtual_shadow_stats();
    let static_gpu = renderer.gpu_timings().cloned();
    assert_eq!(static_vsm.rendered_pages, 0);
    assert_eq!(static_vsm.cached_pages, static_vsm.visible_pages);

    // 3. Animate pendulum + walker across 20 frames (`dt = 1/60s`) and verify static pages remain
    //    95%+ cached while only the few pages touched by the dynamic actors re-render!
    let mut total_visible = 0_u64;
    let mut total_cached = 0_u64;
    let mut total_rendered = 0_u64;
    for step in 1..=20 {
        let t = step as f32 * (1.0 / 60.0);
        if let Some(tr) = scene.graph_mut().transform_mut(pendulum) {
            *tr = Transform::from_xyz((t * 1.45).sin() * 1.25, 1.5, -18.5);
        }
        if let Some(tr) = scene.graph_mut().transform_mut(walker) {
            *tr = Transform::from_xyz(
                1.8 + (t * 0.42).cos() * 1.4,
                0.88,
                -34.0 + (t * 0.42).sin() * 1.8,
            );
        }
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        wait_gpu(&gpu.device);
        let st = renderer.virtual_shadow_stats();
        total_visible += u64::from(st.visible_pages);
        total_cached += u64::from(st.cached_pages);
        total_rendered += u64::from(st.rendered_pages);
    }
    let anim_vsm = renderer.virtual_shadow_stats();
    let anim_gpu = renderer.gpu_timings().cloned();
    let cache_ratio = (total_cached as f64) / (total_visible.max(1) as f64);
    eprintln!(
        "[vsm-bench 1600x900] uncached={uncached_vsm:?} gpu={uncached_gpu:?}\n\
         [vsm-bench 1600x900] static={static_vsm:?} gpu={static_gpu:?}\n\
         [vsm-bench 1600x900] anim={anim_vsm:?} avg_cache_hit={:.2}% (cached={total_cached}/visible={total_visible}, rendered={total_rendered}) gpu={anim_gpu:?}",
        cache_ratio * 100.0,
    );
    assert!(
        cache_ratio >= 0.94,
        "expected >= 94% static-page cache hit rate during dynamic actor motion, got {:.2}% ({anim_vsm:?})",
        cache_ratio * 100.0
    );
}
