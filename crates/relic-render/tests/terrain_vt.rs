//! Public-API integration & `--release` paired GPU benchmark test for Wave 40C Clipmap Virtual
//! Texturing, Slope-Adaptive Triplanar Cliffs, and World-Space Decal Baking (`--features terrain-clipmaps`).

#![cfg(feature = "terrain-clipmaps")]

use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use relic_core::{
    AmbientLight, Camera, DirectionalLight, HeightField, HemisphereLight, Scene, TerrainConfig,
    TerrainDecal, TerrainPalette, VirtualTerrainConfig,
};
use relic_render::{GpuContext, GpuContextOptions, OffscreenTarget, Renderer, TargetFormats};

fn showcase_decals() -> Vec<TerrainDecal> {
    vec![
        TerrainDecal::road_ribbon(
            [
                [10.0, 255.0],
                [24.0, 175.0],
                [16.0, 72.0],
                [-6.0, 24.0],
                [14.0, -26.0],
                [-12.0, -88.0],
                [16.0, -155.0],
                [-8.0, -235.0],
            ],
            6.2,
        )
        .with_shoulder_width(2.6)
        .with_albedo_hex(0xc4b59d),
        TerrainDecal::plaza([16.0, 72.0], [15.5, 11.5], 0.20),
        TerrainDecal::crater([-28.0, 106.0], 8.0, 18.5),
        TerrainDecal::crater([48.0, 15.0], 10.0, 23.0),
    ]
}

#[test]
fn paired_1600x900_gpu_timings_and_toroidal_steady_state() {
    let Ok(gpu) = GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) else {
        return;
    };
    let has_timestamps = relic_render::supports_gpu_timings(&gpu.device);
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

    let base_scene = Scene::new()
        .with_background(0x243448)
        .with_ambient_light(AmbientLight::new(0xcad9ef, 0.15))
        .with_hemisphere_light(HemisphereLight::new(0x9ec6f4, 0x544538, 0.44))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.72, 0.34, 0.60), 2.75))
        .with_terrain(
            TerrainConfig::new(Arc::clone(&hf))
                .with_world_size(2048.0)
                .with_max_height(340.0)
                .with_grid_resolution(128)
                .with_ring_count(6)
                .with_palette(TerrainPalette::new().with_snowline(0.66)),
        );

    let vt_scene = Scene::new()
        .with_background(0x243448)
        .with_ambient_light(AmbientLight::new(0xcad9ef, 0.15))
        .with_hemisphere_light(HemisphereLight::new(0x9ec6f4, 0x544538, 0.44))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.72, 0.34, 0.60), 2.75))
        .with_terrain(
            TerrainConfig::new(Arc::clone(&hf))
                .with_world_size(2048.0)
                .with_max_height(340.0)
                .with_grid_resolution(128)
                .with_ring_count(6)
                .with_palette(TerrainPalette::new().with_snowline(0.66))
                .with_virtual_terrain(
                    VirtualTerrainConfig::new()
                        .with_clipmap_levels(4)
                        .with_tile_resolution(512)
                        .with_finest_texel_size_m(0.40)
                        .with_triplanar_cliffs(true),
                )
                .with_decals(showcase_decals()),
        );

    for (label, scene, expect_vt) in [
        ("TerrainPass CDLOD baseline (no VT)", &base_scene, false),
        (
            "TerrainPass 4x512 Clipmap VT + Triplanar Cliffs + 4 Decals",
            &vt_scene,
            true,
        ),
    ] {
        let mut renderer = Renderer::new(&gpu.device, formats);
        if has_timestamps {
            assert!(renderer.set_gpu_timings(&gpu.queue, true));
        }
        let mut gpu_ms = Vec::with_capacity(48);
        let mut cpu_us = Vec::with_capacity(48);

        for frame_idx in 0..56 {
            let t0 = Instant::now();
            renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
            let prep_us = t0.elapsed().as_secs_f64() * 1e6;
            gpu.device
                .poll(relic_render::wgpu::PollType::wait_indefinitely())
                .expect("device poll succeeds");

            if expect_vt && frame_idx >= 1 {
                let st = renderer.terrain_vt_stats().expect("VT stats present");
                assert_eq!(st.texels_updated_last_frame, 0);
                assert_eq!(st.bytes_uploaded_last_frame, 0);
                assert_eq!(st.upload_calls_last_frame, 0);
            }

            if frame_idx >= 8 {
                cpu_us.push(prep_us);
                if has_timestamps
                    && let Some(t) = renderer.gpu_timings()
                    && let Some(ms) = t.pass_ms("scene")
                    && ms > 0.0
                {
                    gpu_ms.push(ms);
                }
            }
        }

        cpu_us.sort_by(|a, b| a.total_cmp(b));
        let cpu_med = cpu_us[cpu_us.len() / 2];
        if !gpu_ms.is_empty() {
            gpu_ms.sort_by(|a, b| a.total_cmp(b));
            let med = gpu_ms[gpu_ms.len() / 2];
            let p90 = gpu_ms[(gpu_ms.len() * 9 / 10).min(gpu_ms.len() - 1)];
            eprintln!(
                "paired_1600x900 [{label}] draws={} tris={} | GPU median={med:.3} ms, p90={p90:.3} ms | CPU encode median={cpu_med:.1} us",
                renderer.stats().draw_calls,
                renderer.stats().triangles,
            );
            if cfg!(not(debug_assertions)) && expect_vt {
                assert!(
                    med < 1.5,
                    "Clipmap VT + Triplanar Cliffs median GPU time {med:.3} ms exceeded 1.5 ms target"
                );
            }
        }
    }
}
