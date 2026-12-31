//! Metal / WebGPU regression & benchmark tests for Clipmap Virtual Texturing, toroidal wraparound
//! continuity, zero-upload steady state, world-space decal baking, and slope-adaptive triplanar
//! stratified cliff projection.

use std::sync::Arc;

use glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, HeightField, HemisphereLight, Scene, TerrainConfig,
    TerrainDecal, TerrainPalette, TerrainVtDebugMode, VirtualTerrainConfig,
};

use crate::{GpuContext, GpuContextOptions, OffscreenTarget, Renderer, TargetFormats};

/// Reads back raw RGBA8 bytes from layer `layer` of a `res × res` (`res % 64 == 0`) `D2Array` texture.
fn read_clipmap_layer_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    res: u32,
    layer: u32,
) -> Vec<u8> {
    assert_eq!(
        (res * 4) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
        0,
        "test tile resolution * 4 must align to 256 bytes"
    );
    let byte_len = (res as u64) * (res as u64) * 4;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain-vt-test-readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(res * 4),
                rows_per_image: Some(res),
            },
        },
        wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |res| {
        assert!(res.is_ok(), "clipmap layer map_async failed");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll succeeds");
    let mapped = slice.get_mapped_range().expect("mapped range");
    let bytes = mapped.to_vec();
    drop(mapped);
    readback.unmap();
    bytes
}

fn sample_decals() -> Vec<TerrainDecal> {
    vec![
        TerrainDecal::road_ribbon(
            [
                [-260.0, 220.0],
                [-90.0, 110.0],
                [25.0, 10.0],
                [140.0, -95.0],
                [240.0, -210.0],
            ],
            5.5,
        )
        .with_shoulder_width(2.2)
        .with_albedo_hex(0xb5a894),
        TerrainDecal::crater([-45.0, 35.0], 9.0, 21.0),
        TerrainDecal::plaza([25.0, 10.0], [16.0, 12.0], 0.32),
    ]
}

#[test]
fn terrain_vt_zero_upload_steady_state_and_shader_only_toggles() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::single_sample();
    let mut renderer = Renderer::new(&gpu.device, formats);
    let target = OffscreenTarget::new(&gpu.device, 320, 180, formats);

    let hf = Arc::new(HeightField::procedural(128, 77));
    let vt_cfg = VirtualTerrainConfig::new()
        .with_clipmap_levels(4)
        .with_tile_resolution(128)
        .with_finest_texel_size_m(0.5);
    let mut scene = Scene::new()
        .with_background(0x203040)
        .with_directional_light(DirectionalLight::new(Vec3::new(0.6, 0.5, -0.6), 2.4))
        .with_terrain(
            TerrainConfig::new(hf)
                .with_world_size(1024.0)
                .with_max_height(220.0)
                .with_virtual_terrain(vt_cfg)
                .with_decals(sample_decals()),
        );
    let camera = Camera::perspective(
        Vec3::new(15.0, 85.0, 140.0),
        Vec3::new(0.0, 35.0, 0.0),
        Vec3::Y,
        0.75,
        16.0 / 9.0,
        1.0,
        3000.0,
    );

    // Frame 0: cold-start initializes all 4 rings (4 * 128 * 128 = 65_536 texels).
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let s0 = renderer.terrain_vt_stats().expect("VT stats active");
    assert_eq!(s0.clipmap_levels, 4);
    assert_eq!(s0.tile_resolution, 128);
    assert_eq!(s0.active_decals, 3);
    assert_eq!(s0.texels_updated_last_frame, 4 * 128 * 128);
    assert_eq!(s0.bytes_uploaded_last_frame, 4 * 128 * 128 * 8);

    // Frames 1..4 with stationary camera: strictly 0 texels and 0 bytes uploaded!
    for _ in 0..3 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let st = renderer.terrain_vt_stats().expect("VT stats active");
        assert_eq!(st.texels_updated_last_frame, 0);
        assert_eq!(st.bytes_uploaded_last_frame, 0);
        assert_eq!(st.upload_calls_last_frame, 0);
    }

    // Toggling shader-only controls (`triplanar_cliffs` or `debug_mode`) must ALSO upload 0 bytes!
    if let Some(mut t) = scene.terrain().cloned() {
        t.set_virtual_terrain(Some(
            vt_cfg
                .with_triplanar_cliffs(false)
                .with_debug_mode(TerrainVtDebugMode::ClipmapRings),
        ));
        scene.set_terrain(Some(t));
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let s_toggle = renderer.terrain_vt_stats().expect("VT stats active");
    assert_eq!(
        s_toggle.texels_updated_last_frame, 0,
        "toggling triplanar/debug uniforms must not rebake planar XZ virtual textures"
    );
    assert_eq!(s_toggle.bytes_uploaded_last_frame, 0);
}

#[test]
fn terrain_vt_toroidal_wraparound_matches_fresh_bake_bit_for_bit() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::single_sample();
    let res = 128_u32;
    let vt_cfg = VirtualTerrainConfig::new()
        .with_clipmap_levels(4)
        .with_tile_resolution(res)
        .with_finest_texel_size_m(0.5);
    // Level 0 world span is 128 * 0.5 = 64.0 m, so scrolling from (-85, -70) to (+95, +82)
    // wraps completely around the 128x128 torus ~3 times across both negative and positive axes!
    let hf = Arc::new(HeightField::procedural(128, 90210));
    let terrain = TerrainConfig::new(hf)
        .with_world_size(1024.0)
        .with_max_height(240.0)
        .with_virtual_terrain(vt_cfg)
        .with_decals(sample_decals());
    let scene = Scene::new()
        .with_background(0x1e2c3d)
        .with_ambient_light(AmbientLight::new(0xcad9ef, 0.16))
        .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x4d4338, 0.42))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.7, 0.45, -0.55), 2.5))
        .with_terrain(terrain);

    let mut pass_scrolled = crate::TerrainPass::new(&gpu.device, formats);
    let atlas = crate::ShadowAtlas::with_size(&gpu.device, 2);
    let target_scrolled = OffscreenTarget::new(&gpu.device, 256, 256, formats);

    let waypoints = [
        [-85.0_f32, -70.0_f32],
        [-68.3, -55.2],
        [-49.1, -33.7],
        [-24.6, -12.4],
        [-3.2, -0.8],
        [4.5, 3.1],
        [19.8, 16.4],
        [38.2, 29.9],
        [57.7, 46.2],
        [78.4, 64.8],
        [69.1, 58.0], // reverse direction mid-scroll to exercise negative dx/dz too!
        [83.6, 71.3],
        [95.4, 82.6],
    ];

    for (step_idx, &[cx, cz]) in waypoints.iter().enumerate() {
        let cam = Camera::perspective(
            Vec3::new(cx, 110.0, cz),
            Vec3::new(cx + 12.0, 35.0, cz - 75.0),
            Vec3::Y,
            0.75,
            1.0,
            1.0,
            3000.0,
        );
        pass_scrolled.prepare(
            &gpu.device,
            &gpu.queue,
            &scene,
            scene.terrain().expect("terrain set"),
            &cam,
            formats,
            &atlas,
            super::TerrainShadowInfo::default(),
            false,
        );
        let st = pass_scrolled.vt_stats().expect("vt active");
        if step_idx > 0 {
            // Each incremental step (< 22 m < 64 m span) must update strictly O(perimeter) < full 4*R^2.
            assert!(
                st.texels_updated_last_frame > 0
                    && st.texels_updated_last_frame < u64::from(4 * res * res),
                "step {step_idx} should perform incremental O(perimeter) update, got {}",
                st.texels_updated_last_frame
            );
        }
    }

    let final_xz = waypoints[waypoints.len() - 1];
    let final_cam = Camera::perspective(
        Vec3::new(final_xz[0], 110.0, final_xz[1]),
        Vec3::new(final_xz[0] + 12.0, 35.0, final_xz[1] - 75.0),
        Vec3::Y,
        0.75,
        1.0,
        1.0,
        3000.0,
    );

    // Cold-start a brand-new TerrainPass directly at `final_cam`.
    let mut pass_fresh = crate::TerrainPass::new(&gpu.device, formats);
    let target_fresh = OffscreenTarget::new(&gpu.device, 256, 256, formats);
    pass_fresh.prepare(
        &gpu.device,
        &gpu.queue,
        &scene,
        scene.terrain().expect("terrain set"),
        &final_cam,
        formats,
        &atlas,
        super::TerrainShadowInfo::default(),
        false,
    );

    let clip_scrolled = pass_scrolled.vt_clipmap().expect("scrolled clipmap");
    let clip_fresh = pass_fresh.vt_clipmap().expect("fresh clipmap");
    assert_eq!(
        clip_scrolled.stats().level_origins,
        clip_fresh.stats().level_origins
    );

    // Verify 100% bit-exact physical GPU texture equality across all 4 clipmap layers!
    for layer in 0..4 {
        let alb_s = read_clipmap_layer_rgba8(
            &gpu.device,
            &gpu.queue,
            clip_scrolled.albedo_texture(),
            res,
            layer,
        );
        let alb_f = read_clipmap_layer_rgba8(
            &gpu.device,
            &gpu.queue,
            clip_fresh.albedo_texture(),
            res,
            layer,
        );
        assert_eq!(
            alb_s, alb_f,
            "albedo clipmap layer {layer} drifted after multi-wraparound toroidal scrolling"
        );

        let nrm_s = read_clipmap_layer_rgba8(
            &gpu.device,
            &gpu.queue,
            clip_scrolled.normal_texture(),
            res,
            layer,
        );
        let nrm_f = read_clipmap_layer_rgba8(
            &gpu.device,
            &gpu.queue,
            clip_fresh.normal_texture(),
            res,
            layer,
        );
        assert_eq!(
            nrm_s, nrm_f,
            "normal clipmap layer {layer} drifted after multi-wraparound toroidal scrolling"
        );
    }

    // Also render both passes and confirm pixel-identical rendered output!
    for (pass, target) in [
        (&pass_scrolled, &target_scrolled),
        (&pass_fresh, &target_fresh),
    ] {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rp = target.begin(&mut enc, wgpu::Color::BLACK);
            pass.draw(&mut rp);
        }
        gpu.queue.submit([enc.finish()]);
    }
    let px_scrolled = target_scrolled
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback");
    let px_fresh = target_fresh
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback");
    assert_eq!(px_scrolled, px_fresh);
}

#[test]
fn triplanar_cliffs_eliminate_vertical_uv_stretching_and_decals_add_zero_draws() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };
    let formats = TargetFormats::single_sample();
    let mut renderer = Renderer::new(&gpu.device, formats);
    let w = 256_u32;
    let h = 256_u32;
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);

    // Build a sheer vertical mesa escarpment facing +Z at z = 0 (rising from 0 m to 160 m over 8 m
    // -> slope dh/dz = 20, 1 - n.y > 0.95) with a flat valley apron in front (z > 4 m).
    let n = 256_u32;
    let world_size = 512.0_f32;
    let max_height = 160.0_f32;
    let mut samples = Vec::with_capacity((n * n) as usize);
    for iz in 0..n {
        let z = (iz as f32 / (n - 1) as f32 - 0.5) * world_size;
        let h_norm = (1.0 - ((z + 4.0) / 8.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        for _ix in 0..n {
            samples.push(h_norm);
        }
    }
    let hf = Arc::new(HeightField::new(n, n, samples));
    let palette = TerrainPalette::new()
        .with_rock_hex(0x8a6d56)
        .with_snowline(0.98);

    // Camera looks straight at the sheer vertical cliff wall (z ~ 0, y ~ 15..135 m).
    let camera = Camera::perspective(
        Vec3::new(0.0, 72.0, 125.0),
        Vec3::new(0.0, 72.0, 0.0),
        Vec3::Y,
        0.72,
        1.0,
        1.0,
        2000.0,
    );

    let make_scene = |triplanar: bool, decals: Vec<TerrainDecal>, mode: TerrainVtDebugMode| {
        let vt = VirtualTerrainConfig::new()
            .with_tile_resolution(128)
            .with_finest_texel_size_m(0.5)
            .with_triplanar_cliffs(triplanar)
            .with_debug_mode(mode);
        Scene::new()
            .with_background(0x101820)
            .with_ambient_light(AmbientLight::new(0xdbe8ff, 0.18))
            .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x4d4338, 0.35))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.45, 0.52, 0.72), 2.6))
            .with_terrain(
                TerrainConfig::new(Arc::clone(&hf))
                    .with_world_size(world_size)
                    .with_max_height(max_height)
                    .with_grid_resolution(128)
                    .with_palette(palette)
                    .with_virtual_terrain(vt)
                    .with_decals(decals),
            )
    };

    // 1. Planar XZ VT only (`triplanar_cliffs = false`): vertically stretched top-down UVs.
    let scene_planar = make_scene(false, Vec::new(), TerrainVtDebugMode::Shaded);
    renderer.render(&gpu.device, &gpu.queue, &scene_planar, &camera, &target);
    let draws_no_decals = renderer.stats().draw_calls;
    let px_planar = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback planar");

    // 2. Slope-adaptive Triplanar Cliffs (`triplanar_cliffs = true`) + baked decals.
    let scene_triplanar = make_scene(true, sample_decals(), TerrainVtDebugMode::Shaded);
    renderer.render(&gpu.device, &gpu.queue, &scene_triplanar, &camera, &target);
    let draws_with_decals = renderer.stats().draw_calls;
    assert_eq!(
        draws_no_decals, draws_with_decals,
        "world-space decals baked into clipmap VT must add 0 extra draw calls"
    );
    let px_triplanar = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("readback triplanar");

    // Measure vertical row-to-row luminance gradient across the cliff face center band
    // (x in 96..160, y in 72..184). Triplanar horizontal sedimentary strata produce strong crisp
    // vertical row-to-row frequency compared to stretched top-down XZ UVs!
    let vertical_energy = |rgba: &[u8]| -> f64 {
        let luma = |x: u32, y: u32| -> f64 {
            let idx = ((y * w + x) * 4) as usize;
            0.2126 * f64::from(rgba[idx])
                + 0.7152 * f64::from(rgba[idx + 1])
                + 0.0722 * f64::from(rgba[idx + 2])
        };
        let mut sum = 0.0_f64;
        for x in 96..160 {
            for y in 72..184 {
                sum += (luma(x, y + 1) - luma(x, y)).abs();
            }
        }
        sum / (64.0 * 112.0)
    };
    let e_planar = vertical_energy(&px_planar);
    let e_triplanar = vertical_energy(&px_triplanar);
    assert!(
        e_triplanar > e_planar * 2.5 && e_triplanar > 4.0,
        "expected crisp vertical strata variation on cliff wall with triplanar ON (triplanar={e_triplanar:.2} vs stretched_planar={e_planar:.2})"
    );

    // 3. Verify diagnostic debug modes (`ClipmapRings` and `TriplanarBlend`) render distinct views.
    for mode in [
        TerrainVtDebugMode::ClipmapRings,
        TerrainVtDebugMode::TriplanarBlend,
    ] {
        let dbg_scene = make_scene(true, sample_decals(), mode);
        renderer.render(&gpu.device, &gpu.queue, &dbg_scene, &camera, &target);
        let px_dbg = target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("readback debug");
        assert_ne!(
            px_dbg, px_triplanar,
            "debug mode {mode:?} must differ from Shaded"
        );
    }
}

#[test]
fn terrain_vt_gpu_timings_1600x900_paired_under_1_5_ms() {
    let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) else {
        return;
    };
    if !crate::timing::supports_gpu_timings(&gpu.device) {
        return;
    }
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, 1600, 900, formats);
    let hf = Arc::new(HeightField::procedural(512, 104_729));
    let camera = Camera::perspective(
        Vec3::new(36.0, 118.0, 285.0),
        Vec3::new(0.0, 62.0, -45.0),
        Vec3::Y,
        0.72,
        1600.0 / 900.0,
        2.5,
        3400.0,
    );

    let baseline_scene = Scene::new()
        .with_background(0x2a3b52)
        .with_ambient_light(AmbientLight::new(0xcad9ef, 0.14))
        .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x4d4338, 0.42))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.72, 0.34, -0.60), 2.6))
        .with_terrain(
            TerrainConfig::new(Arc::clone(&hf))
                .with_world_size(2048.0)
                .with_max_height(320.0)
                .with_grid_resolution(128)
                .with_ring_count(6),
        );

    let vt_scene = Scene::new()
        .with_background(0x2a3b52)
        .with_ambient_light(AmbientLight::new(0xcad9ef, 0.14))
        .with_hemisphere_light(HemisphereLight::new(0x9bc4f2, 0x4d4338, 0.42))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.72, 0.34, -0.60), 2.6))
        .with_terrain(
            TerrainConfig::new(Arc::clone(&hf))
                .with_world_size(2048.0)
                .with_max_height(320.0)
                .with_grid_resolution(128)
                .with_ring_count(6)
                .with_virtual_terrain(
                    VirtualTerrainConfig::new()
                        .with_clipmap_levels(4)
                        .with_tile_resolution(512)
                        .with_finest_texel_size_m(0.4)
                        .with_triplanar_cliffs(true),
                )
                .with_decals(sample_decals()),
        );

    for (label, scene, expect_vt) in [
        ("baseline_cdlod", &baseline_scene, false),
        ("clipmap_vt_triplanar", &vt_scene, true),
    ] {
        let mut renderer = Renderer::new(&gpu.device, formats);
        assert!(renderer.set_gpu_timings(&gpu.queue, true));
        let mut times = Vec::with_capacity(32);
        for frame_idx in 0..40 {
            renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll succeeds");
            if expect_vt && frame_idx >= 1 {
                let st = renderer.terrain_vt_stats().expect("vt stats");
                assert_eq!(st.bytes_uploaded_last_frame, 0);
            }
            if frame_idx >= 8
                && let Some(t) = renderer.gpu_timings()
                && let Some(ms) = t.pass_ms("scene")
                && ms > 0.0
            {
                times.push(ms);
            }
        }
        assert!(!times.is_empty(), "expected GPU timestamp samples");
        times.sort_by(|a, b| a.total_cmp(b));
        let med = times[times.len() / 2];
        let p90 = times[(times.len() * 9 / 10).min(times.len() - 1)];
        eprintln!(
            "terrain_bench 1600x900 [{label}] (draws={}, tris={}): median={med:.3} ms, p90={p90:.3} ms (n={})",
            renderer.stats().draw_calls,
            renderer.stats().triangles,
            times.len(),
        );
        if cfg!(not(debug_assertions)) && expect_vt {
            assert!(
                med < 1.5,
                "TerrainPass Clipmap VT + Triplanar Cliffs median GPU time {med:.3} ms exceeded 1.5 ms target"
            );
        }
    }
}
