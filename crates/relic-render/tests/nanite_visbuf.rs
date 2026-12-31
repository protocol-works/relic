//! Wave 39B GPU integration, `16×16` tile-classification telemetry, high-PSNR compute-vs-portable
//! deferred visibility-buffer parity, debug visualization, and paired `--release` benchmark tests
//! (`--features "meshlets compute"`).

#![cfg(feature = "meshlets")]

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, Camera, DirectionalLight, GpuMeshletMaterial, HemisphereLight, MeshData,
    MeshletDag, MeshletInstance, MeshletMaterialClass, MeshletMesh, MeshletMicroDetail,
    MeshletVisDebugMode, MeshletVisibilityMode, PointLight, Scene, Transform, build_meshlet_dag,
    sphere_mesh,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats,
};

fn sculpted_sphere_dag() -> Arc<MeshletDag> {
    static DAG: OnceLock<Arc<MeshletDag>> = OnceLock::new();
    Arc::clone(DAG.get_or_init(|| {
        let mut mesh: MeshData = sphere_mesh(1.2, 72, 108);
        for v in &mut mesh.vertices {
            let p = Vec3::from_array(v.pos);
            let dir = p.normalize_or_zero();
            let relief = 1.0
                + 0.08 * (8.0 * dir.x).sin() * (8.0 * dir.y).cos()
                + 0.05 * (11.0 * dir.z).cos();
            v.pos = (dir * (1.2 * relief)).to_array();
            v.normal = dir.to_array();
        }
        Arc::new(build_meshlet_dag(&mesh))
    }))
}

fn dense_micro_dag() -> Arc<MeshletDag> {
    static DAG: OnceLock<Arc<MeshletDag>> = OnceLock::new();
    Arc::clone(DAG.get_or_init(|| {
        let mut mesh: MeshData = sphere_mesh(0.95, 160, 240);
        for v in &mut mesh.vertices {
            let p = Vec3::from_array(v.pos);
            let dir = p.normalize_or_zero();
            let flutes =
                1.0 + 0.07 * (18.0 * dir.x.atan2(dir.z)).cos() + 0.04 * (14.0 * dir.y).sin();
            v.pos = (dir * (0.95 * flutes)).to_array();
            v.normal = dir.to_array();
        }
        Arc::new(build_meshlet_dag(&mesh))
    }))
}

fn seven_material_palette() -> Vec<GpuMeshletMaterial> {
    vec![
        GpuMeshletMaterial::opaque_pbr_hex(0xf0ebe1, 0.34, 0.0).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            2.2,
            0.45,
            0.30,
        ),
        GpuMeshletMaterial::opaque_pbr_hex(0xdab684, 0.52, 0.0).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            1.9,
            0.48,
            0.34,
        ),
        GpuMeshletMaterial::opaque_pbr_hex(0x4a8270, 0.40, 0.54)
            .with_micro_detail(MeshletMicroDetail::FlutedMetal, 3.0, 0.38, 0.24)
            .with_material_class(MeshletMaterialClass::OpaquePbr),
        GpuMeshletMaterial::clearcoat_metal_hex(0xe8af4b, 0.19, 0.96, 0.92, 0.06)
            .with_micro_detail(MeshletMicroDetail::FlutedMetal, 4.2, 0.40, 0.28),
        GpuMeshletMaterial::clearcoat_metal_hex(0x823342, 0.26, 0.32, 1.0, 0.05).with_micro_detail(
            MeshletMicroDetail::StoneVeins,
            2.8,
            0.44,
            0.26,
        ),
        GpuMeshletMaterial::emissive_detail_hex(0x3b2312, 0xffa033, 3.4, 0.28)
            .with_clearcoat(0.55, 0.10)
            .with_material_class(MeshletMaterialClass::EmissiveDetail)
            .with_micro_detail(MeshletMicroDetail::EmissiveFiligree, 3.5, 0.85, 0.20),
        GpuMeshletMaterial::emissive_detail_hex(0x142638, 0x38bdf8, 3.1, 0.26)
            .with_clearcoat(0.50, 0.10)
            .with_material_class(MeshletMaterialClass::EmissiveDetail)
            .with_micro_detail(MeshletMicroDetail::EmissiveFiligree, 4.0, 0.85, 0.20),
    ]
}

fn multi_material_visbuf_scene(dag: &Arc<MeshletDag>) -> (Scene, Camera) {
    let mut scene = Scene::new()
        .with_background(0x142030)
        .with_ambient_light(AmbientLight::new(0xdbe6ff, 0.20))
        .with_hemisphere_light(HemisphereLight::new(0x9bc4fa, 0x4b3b2c, 0.42))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.56, 0.62, 0.55).normalize(), 2.8)
                .with_color_hex(0xffdca8)
                .with_csm(2, 48.0)
                .with_cast_shadow(true),
        );
    scene.studio_fill_intensity = 0.0;
    scene.add_point_light(PointLight::new(
        Vec3::new(-2.2, 1.8, 2.2),
        0xffa640,
        3.6,
        12.0,
    ));
    scene.add_point_light(PointLight::new(
        Vec3::new(2.2, 1.6, 1.8),
        0x48c6ff,
        3.2,
        12.0,
    ));

    let palette = seven_material_palette();

    // Central hero clearcoat-gold sculpture overlapping background multi-material instances so
    // boundary 16x16 tiles actively span 2-3 material classes at once!
    scene.add_meshlet_mesh(
        MeshletMesh::new(Arc::clone(dag), palette[3].to_standard_material())
            .with_xyz(0.0, -0.15, 0.4)
            .with_rotation(Quat::from_rotation_y(0.35))
            .with_uniform_scale(0.95)
            .with_materials(palette.clone())
            .with_material_index(3)
            .with_lod_error_threshold_px(1.0)
            .with_visibility_mode(MeshletVisibilityMode::VisibilityBuffer),
    );

    let offsets = [
        (Vec3::new(-1.85, 0.55, -0.6), 0.78, 0_u32),
        (Vec3::new(1.85, 0.55, -0.6), 0.78, 4),
        (Vec3::new(-1.55, -0.95, -0.3), 0.72, 5),
        (Vec3::new(1.55, -0.95, -0.3), 0.72, 6),
        (Vec3::new(-0.85, 0.95, -1.5), 0.74, 1),
        (Vec3::new(0.85, 0.95, -1.5), 0.74, 2),
    ];
    let instances: Vec<MeshletInstance> = offsets
        .iter()
        .enumerate()
        .map(|(i, &(pos, sc, midx))| {
            MeshletInstance::new(
                Transform::from_translation(pos)
                    .with_rotation(Quat::from_rotation_y((i as f32) * 0.55))
                    .with_scale(Vec3::splat(sc)),
            )
            .with_material_index(midx)
        })
        .collect();
    scene.add_meshlet_mesh(
        MeshletMesh::new(Arc::clone(dag), palette[0].to_standard_material())
            .with_materials(palette)
            .with_instances(instances)
            .with_lod_error_threshold_px(1.0)
            .with_visibility_mode(MeshletVisibilityMode::VisibilityBuffer),
    );

    let cam = Camera::perspective(
        Vec3::new(0.0, 0.35, 6.2),
        Vec3::new(0.0, -0.05, -0.4),
        Vec3::Y,
        0.66,
        16.0 / 9.0,
        0.25,
        120.0,
    );
    (scene, cam)
}

fn rmse_and_psnr(a: &[u8], b: &[u8]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut sq = 0.0_f64;
    let pixels = (a.len() / 4).max(1) as f64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sq += d * d;
        }
    }
    let rmse = (sq / (pixels * 3.0)).sqrt();
    let psnr = if rmse <= 1e-9 {
        99.9
    } else {
        20.0 * (255.0 / rmse).log10()
    };
    (rmse, psnr)
}

#[test]
fn nanite_visbuf_tile_classified_compute_matches_portable_resolve_with_high_psnr() {
    let dag = sculpted_sphere_dag();
    let (scene, cam) = multi_material_visbuf_scene(&dag);
    let (w, h) = (320_u32, 192_u32);
    let expected_total_tiles = w.div_ceil(16) * h.div_ceil(16);

    // Test both subgroupOr (`with_subgroups(true)`) and portable workgroup-atomic (`with_subgroups(false)`)
    // 16x16 tile classifiers!
    let mut ref_compute_rgba: Option<Vec<u8>> = None;
    for want_subgroups in [false, true] {
        let ctx = match GpuContext::headless_with(
            GpuContextOptions::new()
                .with_compute(true)
                .with_subgroups(want_subgroups),
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return;
            }
        };

        for samples in [1_u32, 4_u32] {
            let formats = TargetFormats {
                samples,
                ..TargetFormats::default()
            };
            let target = OffscreenTarget::new(&ctx.device, w, h, formats);

            // 1. Compute 16x16 tile-classified deferred visibility-buffer shading.
            let mut tile_renderer = Renderer::new(&ctx.device, formats);
            tile_renderer.set_gpu_culling(true);
            tile_renderer.set_meshlet_compute_tile_shading(true);
            tile_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
            if want_subgroups && relic_render::supports_subgroups(&ctx.device) {
                assert!(tile_renderer.uses_subgroup_visbuf_tile_classifier());
            } else {
                assert!(!tile_renderer.uses_subgroup_visbuf_tile_classifier());
            }
            let tile_rgba = target
                .read_rgba(&ctx.device, &ctx.queue)
                .expect("tile rgba");
            let stats = tile_renderer
                .read_meshlet_stats(&ctx.device, &ctx.queue)
                .expect("tile stats");

            assert!(
                stats.classified_tiles > 0 && stats.skipped_empty_tiles > 0,
                "expected both occupied and skipped empty sky 16x16 tiles: {stats:?}"
            );
            assert_eq!(
                stats.classified_tiles + stats.skipped_empty_tiles,
                expected_total_tiles,
                "classified + skipped tiles must partition {}x{} viewport tiles ({expected_total_tiles}): {stats:?}",
                w.div_ceil(16),
                h.div_ceil(16),
            );
            assert!(
                stats.material_tile_dispatches > stats.classified_tiles,
                "multi-material boundary tiles must dispatch >= 2 material classes ({stats:?})"
            );

            // 2. Portable fullscreen fragment resolve fallback (`Features::empty()` / `wasm32` path).
            let mut port_renderer = Renderer::new(&ctx.device, formats);
            port_renderer.set_gpu_culling(true);
            port_renderer.set_meshlet_compute_tile_shading(false);
            port_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
            let port_rgba = target
                .read_rgba(&ctx.device, &ctx.queue)
                .expect("port rgba");

            let (rmse, psnr) = rmse_and_psnr(&tile_rgba, &port_rgba);
            println!(
                "[nanite_visbuf_parity] subgroups={want_subgroups} samples={samples} classified={} skipped={} dispatches={} rmse={rmse:.4} psnr={psnr:.2} dB",
                stats.classified_tiles, stats.skipped_empty_tiles, stats.material_tile_dispatches
            );
            assert!(
                psnr >= 45.0,
                "compute tile-classified deferred shading must match portable resolve with PSNR >= 45 dB (got {psnr:.2} dB, rmse={rmse:.4})"
            );

            if samples == 1 {
                if let Some(prev) = ref_compute_rgba.as_ref() {
                    let (_, sg_psnr) = rmse_and_psnr(prev, &tile_rgba);
                    assert!(
                        sg_psnr >= 55.0,
                        "subgroupOr vs atomic tile classifier must produce identical shading (PSNR={sg_psnr:.2} dB)"
                    );
                } else {
                    ref_compute_rgba = Some(tile_rgba);
                }
            }
        }

        // Also verify HDR EffectComposer (`Rgba16Float`) parity.
        let hdr_target = OffscreenTarget::new(&ctx.device, w, h, TargetFormats::default());
        let mut comp_tile =
            EffectComposer::with_config(&ctx.device, w, h, 1, PostProcessConfig::default());
        let mut hdr_tile_r = Renderer::new(&ctx.device, TargetFormats::default());
        hdr_tile_r.set_meshlet_compute_tile_shading(true);
        hdr_tile_r.render_with_composer(
            &mut comp_tile,
            &ctx.device,
            &ctx.queue,
            &scene,
            &cam,
            &hdr_target,
        );
        let hdr_tile_rgba = hdr_target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("hdr tile rgba");

        let mut comp_port =
            EffectComposer::with_config(&ctx.device, w, h, 1, PostProcessConfig::default());
        let mut hdr_port_r = Renderer::new(&ctx.device, TargetFormats::default());
        hdr_port_r.set_meshlet_compute_tile_shading(false);
        hdr_port_r.render_with_composer(
            &mut comp_port,
            &ctx.device,
            &ctx.queue,
            &scene,
            &cam,
            &hdr_target,
        );
        let hdr_port_rgba = hdr_target
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("hdr port rgba");
        let (hdr_rmse, hdr_psnr) = rmse_and_psnr(&hdr_tile_rgba, &hdr_port_rgba);
        assert!(
            hdr_psnr >= 45.0,
            "HDR EffectComposer compute tile-classified vs portable resolve PSNR too low: {hdr_psnr:.2} dB (rmse={hdr_rmse:.4})"
        );
        // 3. Zero-compute Portable Baseline Resolve (`set_gpu_culling(false)` +
        //    `set_meshlet_compute_tile_shading(false)` on WebGPU baseline limits, zero compute
        //    dispatches — matches `wasm32` / non-compute WebGPU!).
        if !want_subgroups && let Some(ref_rgba) = ref_compute_rgba.as_ref() {
            let target = OffscreenTarget::new(&ctx.device, w, h, TargetFormats::default());
            let mut nocmp_r = Renderer::new(&ctx.device, TargetFormats::default());
            nocmp_r.set_gpu_culling(false);
            nocmp_r.set_meshlet_compute_tile_shading(false);
            nocmp_r.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
            let nocmp_rgba = target
                .read_rgba(&ctx.device, &ctx.queue)
                .expect("zero-compute portable resolve rgba");
            let (rmse, psnr) = rmse_and_psnr(ref_rgba, &nocmp_rgba);
            println!("[nanite_visbuf_zero_compute_portable] rmse={rmse:.4} psnr={psnr:.2} dB");
            assert!(
                psnr >= 45.0,
                "zero-compute CPU-cut portable fragment resolve must match compute tile-shaded image (PSNR={psnr:.2} dB)"
            );
        }
    }

    // 4. Downlevel `Limits::downlevel_defaults()` (`GpuContext::headless()`, 4 storage buffers < 6)
    //    gracefully falls back to uniform-only forward meshlets without panicking!
    if let Ok(base_ctx) = GpuContext::headless() {
        let target = OffscreenTarget::new(&base_ctx.device, w, h, TargetFormats::default());
        let mut base_r = Renderer::new(&base_ctx.device, TargetFormats::default());
        assert!(!base_r.supports_meshlet_visibility_buffer());
        base_r.render(&base_ctx.device, &base_ctx.queue, &scene, &cam, &target);
        let base_rgba = target
            .read_rgba(&base_ctx.device, &base_ctx.queue)
            .expect("downlevel fallback rgba");
        let bg = &base_rgba[0..4];
        let lit_px = base_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| {
                px[0].abs_diff(bg[0]) > 4 || px[1].abs_diff(bg[1]) > 4 || px[2].abs_diff(bg[2]) > 4
            })
            .count();
        assert!(
            lit_px > 8_000,
            "downlevel Limits::downlevel_defaults() forward fallback must render lit geometry (lit_px={lit_px})"
        );
    }
}

#[test]
fn nanite_visbuf_debug_modes_render_distinct_visuals_and_tile_overlays() {
    let ctx = match GpuContext::headless_with(GpuContextOptions::new().with_compute(true)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let dag = sculpted_sphere_dag();
    let (scene, cam) = multi_material_visbuf_scene(&dag);
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&ctx.device, 256, 160, formats);

    let modes = [
        MeshletVisDebugMode::Shaded,
        MeshletVisDebugMode::Clusters,
        MeshletVisDebugMode::Triangles,
        MeshletVisDebugMode::MaterialTiles,
    ];
    let mut frames = Vec::with_capacity(modes.len());

    for mode in modes {
        let mut tile_r = Renderer::new(&ctx.device, formats);
        tile_r.set_meshlet_debug_mode(mode);
        tile_r.set_meshlet_compute_tile_shading(true);
        tile_r.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
        let tile_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("tile dbg");

        let mut port_r = Renderer::new(&ctx.device, formats);
        port_r.set_meshlet_debug_mode(mode);
        port_r.set_meshlet_compute_tile_shading(false);
        port_r.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
        let port_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("port dbg");

        let (_, psnr) = rmse_and_psnr(&tile_rgba, &port_rgba);
        assert!(
            psnr >= 45.0,
            "debug mode {mode:?} compute vs portable PSNR must be >= 45 dB (got {psnr:.2} dB)"
        );

        let mut hues = HashSet::new();
        let mut non_bg = 0_usize;
        let bg = &tile_rgba[0..4];
        for px in tile_rgba.as_chunks::<4>().0 {
            if px[0].abs_diff(bg[0]) > 4 || px[1].abs_diff(bg[1]) > 4 || px[2].abs_diff(bg[2]) > 4 {
                non_bg += 1;
                hues.insert((px[0] / 24, px[1] / 24, px[2] / 24));
            }
        }
        assert!(
            non_bg > 6_000 && hues.len() >= 8,
            "debug mode {mode:?} must produce rich non-empty visualization (non_bg={non_bg}, hues={})",
            hues.len()
        );
        frames.push((mode, tile_rgba));
    }

    for i in 0..frames.len() {
        for j in (i + 1)..frames.len() {
            let (rmse, _) = rmse_and_psnr(&frames[i].1, &frames[j].1);
            assert!(
                rmse > 10.0,
                "debug modes {:?} and {:?} must render visibly distinct outputs (rmse={rmse:.2})",
                frames[i].0,
                frames[j].0
            );
        }
    }
}

#[test]
#[ignore = "manual --release paired Forward Meshlets vs Tile-Classified Deferred VisBuffer benchmark"]
fn bench_forward_meshlets_vs_tile_classified_deferred_visbuf() {
    let ctx = GpuContext::headless_with(
        GpuContextOptions::new()
            .with_compute(true)
            .with_subgroups(true)
            .with_gpu_timings(true),
    )
    .expect("headless GPU context");

    let dag = dense_micro_dag();
    let palette = seven_material_palette();
    let build_bench_scene = |mode: MeshletVisibilityMode| -> (Scene, Camera) {
        let mut scene = Scene::new()
            .with_background(0x142030)
            .with_ambient_light(AmbientLight::new(0xdbe6ff, 0.16))
            .with_hemisphere_light(HemisphereLight::new(0x9bc4fa, 0x4b3b2c, 0.42))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.58, 0.56, 0.59).normalize(), 2.9)
                    .with_color_hex(0xffd8a6)
                    .with_csm(3, 95.0)
                    .with_cast_shadow(true),
            );
        scene.studio_fill_intensity = 0.0;
        for i in 0..12 {
            let z = -2.5 - (i as f32) * 2.2;
            let x = if i % 2 == 0 { -2.8 } else { 2.8 };
            let hex = if i % 2 == 0 { 0xffa640 } else { 0x48c6ff };
            scene.add_point_light(PointLight::new(Vec3::new(x, 2.5, z), hex, 3.2, 10.0));
        }

        // 48 overlapping dense micro-triangle sculptures (3.68M source triangles, ~700k+ drawn
        // micro-triangles across 7 distinct PBR/clearcoat/emissive materials).
        let mut instances = Vec::with_capacity(48);
        for row in 0..8 {
            for col in 0..6 {
                let x = (col as f32 - 2.5) * 1.42;
                let y = ((row + col) % 3) as f32 * 0.48 - 0.35;
                let z = -2.2 - (row as f32) * 1.85;
                let midx = ((row * 6 + col) % palette.len()) as u32;
                instances.push(
                    MeshletInstance::from_xyz(x, y, z)
                        .with_rotation(Quat::from_rotation_y((row * 6 + col) as f32 * 0.37))
                        .with_uniform_scale(0.88)
                        .with_material_index(midx),
                );
            }
        }
        scene.add_meshlet_mesh(
            MeshletMesh::new(Arc::clone(&dag), palette[3].to_standard_material())
                .with_materials(palette.clone())
                .with_instances(instances)
                .with_lod_error_threshold_px(0.55)
                .with_visibility_mode(mode),
        );
        let cam = Camera::perspective(
            Vec3::new(0.0, 1.8, 5.2),
            Vec3::new(0.0, 0.1, -8.5),
            Vec3::Y,
            0.66,
            1600.0 / 900.0,
            0.3,
            160.0,
        );
        (scene, cam)
    };

    let (w, h) = (1600_u32, 900_u32);
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&ctx.device, w, h, formats);

    for (label, mode) in [
        ("Forward Meshlets", MeshletVisibilityMode::Forward),
        (
            "Tile-Classified Deferred VisBuffer",
            MeshletVisibilityMode::VisibilityBuffer,
        ),
    ] {
        let (scene, cam) = build_bench_scene(mode);
        let mut renderer = Renderer::new(&ctx.device, formats);
        renderer.set_gpu_culling(true);
        renderer.set_meshlet_compute_tile_shading(true);

        for _ in 0..12 {
            renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
            ctx.device
                .poll(relic_render::wgpu::PollType::wait_indefinitely())
                .expect("warmup poll");
        }

        let samples_n = 60_usize;
        let mut ms_samples = Vec::with_capacity(samples_n);
        for _ in 0..samples_n {
            let t0 = Instant::now();
            renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
            ctx.device
                .poll(relic_render::wgpu::PollType::wait_indefinitely())
                .expect("timed poll");
            ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms_samples.sort_by(f64::total_cmp);
        let median_ms = ms_samples[samples_n / 2];
        let p90_ms = ms_samples[(samples_n * 9) / 10];
        let stats = renderer
            .read_meshlet_stats(&ctx.device, &ctx.queue)
            .expect("bench meshlet stats");
        let rstats = renderer.stats();
        println!(
            "[BENCH 1600x900] {label:<36} | median={median_ms:6.3} ms | p90={p90_ms:6.3} ms | draws={:3} | tris={} | clusters={} | classified_tiles={} | skipped_sky_tiles={} | tile_dispatches={} | subgroups={}",
            rstats.draw_calls,
            stats.drawn_triangles,
            stats.drawn_clusters,
            stats.classified_tiles,
            stats.skipped_empty_tiles,
            stats.material_tile_dispatches,
            renderer.uses_subgroup_visbuf_tile_classifier(),
        );
    }
}
