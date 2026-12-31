//! Metal / Vulkan / DX12 GPU integration, Hi-Z occlusion, multi-LOD selection, frozen-camera
//! cutaway, and portable CPU fallback parity tests for Wave 40A (`GpuDrivenBindlessCuller` +
//! `Renderer::with_bindless_opaque`).

use glam::{Mat4, Vec3};
use relic_core::{Aabb, PerspectiveCamera, box_mesh};
use relic_render::{
    BindlessDrawBatch, BindlessDrawInstance, GpuContext, GpuCullBounds, GpuDrivenBindlessConfig,
    GpuDrivenBindlessCuller, wgpu,
};
#[cfg(feature = "compute")]
use {
    glam::Quat,
    relic_core::math::hash,
    relic_core::{
        AmbientLight, BoxGeometry, ConeGeometry, CylinderGeometry, DirectionalLight, Geometry,
        HemisphereLight, InstancedMesh, Mesh, Scene, SphereGeometry, StandardMaterial, Texture2D,
        TorusGeometry,
    },
    relic_render::{
        BindlessLighting, BindlessMeshPass, BindlessTextureTable, GpuContextOptions, GpuTexture2D,
        GpuTextureDesc, HiZPyramid, OffscreenTarget, Renderer, TargetFormats,
        supports_bindless_textures, supports_compute,
    },
};

#[test]
fn gpu_cull_bounds_layout_and_portable_cpu_fallback_on_features_empty() {
    assert_eq!(std::mem::size_of::<GpuCullBounds>(), 64);
    assert_eq!(std::mem::align_of::<GpuCullBounds>(), 16);

    let cfg = GpuDrivenBindlessConfig::default()
        .with_frustum_cull(true)
        .with_hiz_occlusion(false)
        .with_lod_distances([50.0, 20.0, -5.0])
        .with_freeze_cull_camera(true);
    // Out-of-order / negative distances sanitize to monotonic non-decreasing thresholds.
    assert_eq!(cfg.sanitized_lod_distances(), [50.0, 50.0, 50.0]);

    let lod_cfg = GpuDrivenBindlessConfig::new().with_lod_distances([15.0, 35.0, 70.0]);
    assert_eq!(lod_cfg.select_lod_tier(8.0, 1.0, 4), 0);
    assert_eq!(lod_cfg.select_lod_tier(22.0, 1.0, 4), 1);
    assert_eq!(lod_cfg.select_lod_tier(50.0, 1.0, 4), 2);
    assert_eq!(lod_cfg.select_lod_tier(95.0, 1.0, 4), 3);
    assert_eq!(lod_cfg.select_lod_tier(95.0, 1.0, 2), 1);

    let gpu = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping portable culler test (no GPU adapter): {e}");
            return;
        }
    };
    assert_eq!(gpu.device.features(), wgpu::Features::empty());

    let mut batch = BindlessDrawBatch::new();
    let lod0 = batch.add_mesh(&box_mesh(Vec3::ONE)).expect("lod0");
    let lod1 = batch.add_mesh(&box_mesh(Vec3::splat(0.9))).expect("lod1");
    let lod2 = batch.add_mesh(&box_mesh(Vec3::splat(0.8))).expect("lod2");
    let lods = [lod0, lod1, lod2];

    let positions = [
        Vec3::new(0.0, 0.0, -8.0),   // visible, LOD 0 (< 15m)
        Vec3::new(0.5, 0.0, -24.0),  // visible, LOD 1 (15..35m)
        Vec3::new(-0.5, 0.0, -48.0), // visible, LOD 2 (>= 35m)
        Vec3::new(0.0, 0.0, 18.0),   // behind camera -> frustum culled
        Vec3::new(95.0, 0.0, -10.0), // far right -> frustum culled
    ];
    let mut instances = Vec::new();
    let mut bounds = Vec::new();
    for (idx, &pos) in positions.iter().enumerate() {
        instances.push(BindlessDrawInstance::from_matrix(
            Mat4::from_translation(pos),
            idx as u32 % 4,
        ));
        bounds.push(GpuCullBounds::from_aabb(
            Aabb::new(pos - Vec3::splat(0.5), pos + Vec3::splat(0.5)),
            &lods,
            idx as u32 % 4,
            idx as u32,
        ));
    }

    let mut culler = GpuDrivenBindlessCuller::with_config(&gpu.device, lod_cfg);
    culler.set_instances(&gpu.device, &gpu.queue, &instances, &bounds);

    let cam_forward = PerspectiveCamera::new(0.75, 16.0 / 9.0, 0.1, 120.0)
        .look_at(Vec3::ZERO, Vec3::NEG_Z)
        .into_camera();
    let stats = culler.cull_cpu_into_batch(&cam_forward, &mut batch);
    assert_eq!(stats.total_instances, 5);
    assert_eq!(stats.visible_instances, 3);
    assert_eq!(stats.frustum_culled, 2);
    assert_eq!(stats.hiz_culled, 0);
    assert_eq!(stats.mdi_draw_calls, 1);
    assert_eq!(
        batch.draw_count(),
        3,
        "each of the 3 LOD slices has 1 survivor"
    );
    assert_eq!(batch.instance_count(), 3);

    // Freeze the cull camera looking down -Z, then turn the render camera to +Z: the culled set
    // must stay locked to `cam_forward`!
    culler.set_config(lod_cfg.with_freeze_cull_camera(true));
    let cam_backward = PerspectiveCamera::new(0.75, 16.0 / 9.0, 0.1, 120.0)
        .look_at(Vec3::ZERO, Vec3::Z)
        .into_camera();
    let frozen_stats = culler.cull_cpu_into_batch(&cam_backward, &mut batch);
    assert_eq!(frozen_stats.visible_instances, 3);
    assert_eq!(frozen_stats.frustum_culled, 2);
}

#[cfg(feature = "compute")]
#[test]
fn single_compute_pass_culls_frustum_and_hiz_selects_lods_and_matches_cpu_parity() {
    let gpu = match GpuContext::headless_with(
        GpuContextOptions::new()
            .with_compute(true)
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    ) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping GPU bindless cull test (no compute adapter): {e}");
            return;
        }
    };
    if !supports_bindless_textures(&gpu.device) || !supports_compute(&gpu.device) {
        eprintln!("skipping GPU bindless cull test: adapter lacks bindless or compute");
        return;
    }
    let Some(mut hiz) = HiZPyramid::try_new(&gpu.device) else {
        eprintln!("skipping GPU bindless cull test: HiZPyramid unsupported");
        return;
    };

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let formats = TargetFormats::single_sample();
    let (w, h) = (320_u32, 240_u32);
    let target_gpu = OffscreenTarget::new(&gpu.device, w, h, formats);
    let target_cpu = OffscreenTarget::new(&gpu.device, w, h, formats);
    let target_occluder = OffscreenTarget::new(&gpu.device, w, h, formats);

    let mut table =
        BindlessTextureTable::try_with_capacity(&gpu.device, &gpu.queue, 16).expect("table");
    let palette: [[u8; 4]; 4] = [
        [235, 65, 55, 255],
        [55, 195, 110, 255],
        [65, 135, 245, 255],
        [245, 195, 55, 255],
    ];
    let gpu_texs: Vec<_> = palette
        .iter()
        .enumerate()
        .map(|(i, px)| {
            GpuTexture2D::new(
                &gpu.device,
                &gpu.queue,
                GpuTextureDesc::srgb(1, 1).with_label(&format!("cull-slot-{i}")),
                px,
            )
        })
        .collect();
    for (i, tex) in gpu_texs.iter().enumerate() {
        assert!(table.set_texture(i as u32, tex));
    }

    let mut batch_gpu = BindlessDrawBatch::new();
    let lod0 = batch_gpu.add_mesh(&box_mesh(Vec3::splat(1.0))).expect("l0");
    let lod1 = batch_gpu.add_mesh(&box_mesh(Vec3::splat(1.0))).expect("l1");
    let lod2 = batch_gpu.add_mesh(&box_mesh(Vec3::splat(1.0))).expect("l2");
    let lods = [lod0, lod1, lod2];

    let mut batch_cpu = BindlessDrawBatch::new();
    let _ = batch_cpu.add_mesh(&box_mesh(Vec3::splat(1.0)));
    let _ = batch_cpu.add_mesh(&box_mesh(Vec3::splat(1.0)));
    let _ = batch_cpu.add_mesh(&box_mesh(Vec3::splat(1.0)));

    let mut pass_gpu =
        BindlessMeshPass::try_new(&gpu.device, formats, &table).expect("bindless pass");
    let mut pass_cpu =
        BindlessMeshPass::try_new(&gpu.device, formats, &table).expect("bindless cpu pass");

    let camera = PerspectiveCamera::new(0.72, w as f32 / h as f32, 0.2, 140.0)
        .look_at(Vec3::new(0.0, 2.0, 12.0), Vec3::new(0.0, 2.0, -20.0))
        .into_camera();

    // Render a giant opaque stone wall at `z = -2.0` (`x in -14..14, y in -4..14`) into
    // `target_occluder`'s depth attachment and build `HiZPyramid` from it!
    let mut wall_scene = Scene::new();
    wall_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(28.0, 18.0, 2.0),
            StandardMaterial::dielectric_hex(0x555555, 0.8),
        )
        .with_xyz(0.0, 5.0, -2.0),
    );
    let mut wall_renderer = Renderer::new(&gpu.device, formats);
    wall_renderer.render(
        &gpu.device,
        &gpu.queue,
        &wall_scene,
        &camera,
        &target_occluder,
    );
    {
        let mut hiz_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        hiz.encode(
            &gpu.device,
            &gpu.queue,
            &mut hiz_enc,
            target_occluder.depth_view().expect("depth view"),
            w,
            h,
            1,
        );
        gpu.queue.submit([hiz_enc.finish()]);
    }

    // Build 40 instances:
    // - 8 foreground visible instances (`z = 3.0 .. 6.0` in front of wall at `z = -2.0`),
    // - 24 behind-wall instances (`z = -12.0 .. -55.0` inside frustum, strictly behind the wall!),
    // - 8 off-frustum instances (`z = +26.0` behind camera).
    let mut instances = Vec::with_capacity(40);
    let mut bounds = Vec::with_capacity(40);
    for i in 0..8 {
        let x = (i as f32 - 3.5) * 1.15;
        let pos = Vec3::new(x, 1.8, 3.5);
        instances.push(BindlessDrawInstance::from_matrix(
            Mat4::from_translation(pos),
            (i % 4) as u32,
        ));
        bounds.push(GpuCullBounds::from_aabb(
            Aabb::new(pos - Vec3::splat(0.5), pos + Vec3::splat(0.5)),
            &lods,
            (i % 4) as u32,
            instances.len() as u32 - 1,
        ));
    }
    for i in 0..24 {
        let col = (i % 6) as f32 - 2.5;
        let row = (i / 6) as f32;
        let pos = Vec3::new(col * 1.3, 1.5 + (row % 2.0) * 0.8, -12.0 - row * 12.0);
        instances.push(BindlessDrawInstance::from_matrix(
            Mat4::from_translation(pos),
            (i % 4) as u32,
        ));
        bounds.push(GpuCullBounds::from_aabb(
            Aabb::new(pos - Vec3::splat(0.5), pos + Vec3::splat(0.5)),
            &lods,
            (i % 4) as u32,
            instances.len() as u32 - 1,
        ));
    }
    for i in 0..8 {
        let pos = Vec3::new((i as f32 - 3.5) * 2.0, 2.0, 28.0);
        instances.push(BindlessDrawInstance::from_matrix(
            Mat4::from_translation(pos),
            (i % 4) as u32,
        ));
        bounds.push(GpuCullBounds::from_aabb(
            Aabb::new(pos - Vec3::splat(0.5), pos + Vec3::splat(0.5)),
            &lods,
            (i % 4) as u32,
            instances.len() as u32 - 1,
        ));
    }

    let cfg_hiz = GpuDrivenBindlessConfig::new()
        .with_frustum_cull(true)
        .with_hiz_occlusion(true)
        .with_lod_distances([18.0, 36.0, 64.0]);
    let mut culler = GpuDrivenBindlessCuller::with_config(&gpu.device, cfg_hiz);
    assert!(culler.is_gpu_compute());
    culler.set_instances(&gpu.device, &gpu.queue, &instances, &bounds);

    let table_bg = table.prepare(&gpu.device).clone();
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        culler.encode_cull_with_hiz(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &camera,
            BindlessLighting::unlit(),
            Some(&hiz),
            &mut batch_gpu,
            &mut pass_gpu,
        );
        {
            let mut rpass = target_gpu.begin(&mut enc, wgpu::Color::BLACK);
            pass_gpu.draw(&mut rpass, &table_bg);
        }
        gpu.queue.submit([enc.finish()]);
    }
    let stats_hiz = culler
        .read_stats(&gpu.device, &gpu.queue)
        .expect("GPU stats readback");
    assert_eq!(stats_hiz.total_instances, 40);
    assert_eq!(stats_hiz.frustum_culled, 8);
    assert_eq!(
        stats_hiz.hiz_culled, 24,
        "all 24 props behind the solid wall must be Hi-Z occluded (got {stats_hiz:?})"
    );
    assert_eq!(stats_hiz.visible_instances, 8);
    assert_eq!(stats_hiz.mdi_draw_calls, 1);

    // Now disable Hi-Z (`with_hiz_occlusion(false)`): GPU culler and CPU fallback must both keep
    // all 32 frustum-visible instances across LODs 0..=2 and produce identical images!
    culler.set_config(cfg_hiz.with_hiz_occlusion(false));
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        culler.encode_cull_with_hiz(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &camera,
            BindlessLighting::unlit(),
            Some(&hiz),
            &mut batch_gpu,
            &mut pass_gpu,
        );
        {
            let mut rpass = target_gpu.begin(&mut enc, wgpu::Color::BLACK);
            pass_gpu.draw(&mut rpass, &table_bg);
        }
        gpu.queue.submit([enc.finish()]);
    }
    let stats_no_hiz = culler
        .read_stats(&gpu.device, &gpu.queue)
        .expect("GPU no-HiZ stats");
    assert_eq!(stats_no_hiz.visible_instances, 32);
    assert_eq!(stats_no_hiz.hiz_culled, 0);
    assert_eq!(stats_no_hiz.frustum_culled, 8);

    let mut cpu_culler =
        GpuDrivenBindlessCuller::with_config(&gpu.device, cfg_hiz.with_hiz_occlusion(false));
    cpu_culler.set_instances(&gpu.device, &gpu.queue, &instances, &bounds);
    let cpu_stats = cpu_culler.cull_cpu_into_batch(&camera, &mut batch_cpu);
    assert_eq!(cpu_stats, stats_no_hiz);
    pass_cpu.upload(
        &gpu.device,
        &gpu.queue,
        &camera,
        BindlessLighting::unlit(),
        &batch_cpu,
    );
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rpass = target_cpu.begin(&mut enc, wgpu::Color::BLACK);
            pass_cpu.draw(&mut rpass, &table_bg);
        }
        gpu.queue.submit([enc.finish()]);
    }

    let rgba_gpu = target_gpu
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("gpu rgba");
    let rgba_cpu = target_cpu
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("cpu rgba");
    assert_eq!(
        rgba_gpu, rgba_cpu,
        "GPU compute compaction and CPU fallback must render bit-identical images"
    );

    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "GPU bindless culler must emit zero validation errors: {val_err:?}"
    );
}

#[cfg(feature = "compute")]
#[test]
fn renderer_gpu_driven_bindless_culls_over_60_percent_behind_walls_and_freezes_camera() {
    let gpu = match GpuContext::headless_with(
        GpuContextOptions::new()
            .with_compute(true)
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    ) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping renderer GPU-driven bindless test (no adapter): {e}");
            return;
        }
    };
    if !supports_bindless_textures(&gpu.device) || !supports_compute(&gpu.device) {
        return;
    }

    let mut scene = Scene::new()
        .with_background(0x101622)
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.25))
        .with_hemisphere_light(HemisphereLight::new(0xcbd5e1, 0x261f1a, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.8, 0.4).normalize(), 2.0)
                .with_cast_shadow(false),
        );

    // Normal-mapped solid masonry occluder wall (`z = -3.0`, height `16 m`, width `64 m`) so
    // `HiZPyramid` captures it in Step 1 of depth prepass!
    let wall_albedo = scene.add_texture(Texture2D::checkerboard(32, 4, 0xc8b89e, 0x8e7f68));
    let wall_normal = scene.add_texture(Texture2D::normal_wave(32, 4.0, 0.5));
    let wall_mat = StandardMaterial::from_hex(0xe5d8c5)
        .with_albedo_map(wall_albedo)
        .with_normal_map(wall_normal);
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(64.0, 16.0, 2.5), wall_mat)
            .with_xyz(0.0, 8.0, -3.0)
            .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(120.0, 0.4, 140.0), wall_mat)
            .with_xyz(0.0, -0.2, -45.0)
            .with_cast_shadow(false),
    );

    // 16 distinct albedo textures across 16 multi-LOD `InstancedMesh` batches (`4,000` props:
    // `600` in front of the wall, `3,000` strictly behind the wall inside the frustum = 75%
    // Hi-Z occluded, and `400` behind the camera).
    let geoms_lod0: [Geometry; 4] = [
        CylinderGeometry::uniform(0.38, 2.6, 16),
        ConeGeometry::new(0.45, 3.2, 12),
        SphereGeometry::new(0.55, 18),
        TorusGeometry::new(0.42, 0.16, 12, 24),
    ];
    let geoms_lod1: [Geometry; 4] = [
        CylinderGeometry::uniform(0.38, 2.6, 8),
        ConeGeometry::new(0.45, 3.2, 6),
        SphereGeometry::new(0.55, 8),
        TorusGeometry::new(0.42, 0.16, 6, 12),
    ];

    let mut buckets: Vec<Vec<Mat4>> = (0..16).map(|_| Vec::with_capacity(260)).collect();
    for i in 0..4_000_usize {
        let seed = i as i32;
        let h1 = hash(seed, 11);
        let h2 = hash(seed, 29);
        let pos = if i < 600 {
            Vec3::new((h1 - 0.5) * 18.0, 1.3, 2.0 + h2 * 14.0)
        } else if i < 3_600 {
            let z = -8.0 - h1 * 78.0;
            let max_x = (24.0 - z) * 0.42;
            Vec3::new((h2 - 0.5) * 2.0 * max_x, 1.3, z)
        } else {
            Vec3::new((h1 - 0.5) * 24.0, 1.3, 36.0 + h2 * 15.0)
        };
        let xf =
            Mat4::from_rotation_translation(Quat::from_rotation_y(h1 * std::f32::consts::PI), pos);
        buckets[i % 16].push(xf);
    }

    for (b_idx, mats) in buckets.into_iter().enumerate() {
        let c1 = 0x404040 | ((b_idx as u32 * 0x17293b) & 0xbfbfbf);
        let c2 = 0x202020 | (((b_idx as u32 + 5) * 0x2b194d) & 0xdfdfdf);
        let tex_id = scene.add_texture(Texture2D::checkerboard(32, 4, c1, c2));
        let mat = StandardMaterial::from_hex(0xffffff)
            .with_albedo_map(tex_id)
            .with_roughness(0.4);
        let g = b_idx % 4;
        scene.add_instanced_mesh(
            InstancedMesh::from_matrices(geoms_lod0[g].clone(), mat, mats)
                .with_lod_level(28.0, geoms_lod1[g].clone())
                .with_cast_shadow(false),
        );
    }

    let formats = TargetFormats::single_sample();
    let (w, h) = (480_u32, 270_u32);
    let target_hiz = OffscreenTarget::new(&gpu.device, w, h, formats);
    let target_unoccluded = OffscreenTarget::new(&gpu.device, w, h, formats);
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let entrance_cam = PerspectiveCamera::new(0.66, target_hiz.aspect(), 0.4, 220.0)
        .look_at(Vec3::new(0.0, 4.2, 24.0), Vec3::new(0.0, 3.6, -18.0))
        .into_camera();

    let mut renderer = Renderer::new(&gpu.device, formats).with_bindless_opaque(true);
    renderer.render(&gpu.device, &gpu.queue, &scene, &entrance_cam, &target_hiz);
    assert_eq!(renderer.stats().bindless_mdi_calls, 1);
    assert_eq!(renderer.stats().bindless_collapsed_draws, 16);

    let gpu_stats = renderer
        .read_bindless_cull_stats(&gpu.device, &gpu.queue)
        .expect("readback bindless cull stats");
    assert_eq!(gpu_stats.total_instances, 4_000);
    assert_eq!(gpu_stats.mdi_draw_calls, 1);
    assert!(
        gpu_stats.hiz_occluded_ratio() > 0.60,
        "expected > 60% GPU Hi-Z occlusion behind stone wall, got {:.1}% ({gpu_stats:?})",
        gpu_stats.hiz_occluded_ratio() * 100.0
    );

    // Freeze cull camera at `entrance_cam`, then orbit render camera to a high side-cutaway angle
    // looking down behind the wall!
    let cutaway_cam = PerspectiveCamera::new(0.66, target_hiz.aspect(), 0.4, 260.0)
        .look_at(Vec3::new(48.0, 38.0, -18.0), Vec3::new(0.0, 2.0, -32.0))
        .into_camera();
    renderer.set_gpu_driven_bindless_config(
        GpuDrivenBindlessConfig::new()
            .with_frustum_cull(true)
            .with_hiz_occlusion(true)
            .with_freeze_cull_camera(true),
    );
    renderer.set_bindless_frozen_cull_camera(Some(entrance_cam));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cutaway_cam, &target_hiz);
    let frozen_stats = renderer
        .read_bindless_cull_stats(&gpu.device, &gpu.queue)
        .expect("frozen readback");
    assert_eq!(
        frozen_stats.visible_instances, gpu_stats.visible_instances,
        "frozen cull camera must preserve exact entrance visible count while orbiting"
    );
    assert_eq!(frozen_stats.hiz_culled, gpu_stats.hiz_culled);

    // Now keep the cull camera frozen at `entrance_cam` from the same `cutaway_cam`, but turn
    // `hiz_occlusion` OFF: all 3,000 behind-wall props inside the frozen frustum must reappear!
    renderer.set_gpu_driven_bindless_config(
        GpuDrivenBindlessConfig::new()
            .with_frustum_cull(true)
            .with_hiz_occlusion(false)
            .with_freeze_cull_camera(true),
    );
    renderer.set_bindless_frozen_cull_camera(Some(entrance_cam));
    renderer.render(
        &gpu.device,
        &gpu.queue,
        &scene,
        &cutaway_cam,
        &target_unoccluded,
    );
    let unoccluded_stats = renderer
        .read_bindless_cull_stats(&gpu.device, &gpu.queue)
        .expect("unoccluded readback");
    assert_eq!(unoccluded_stats.hiz_culled, 0);
    assert_eq!(
        unoccluded_stats.visible_instances,
        frozen_stats.visible_instances + frozen_stats.hiz_culled
    );

    let rgba_culled = target_hiz
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("culled cutaway rgba");
    let rgba_unoccluded = target_unoccluded
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("unoccluded cutaway rgba");
    let differing_pixels = rgba_culled
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_unoccluded.as_chunks::<4>().0)
        .filter(|(a, b)| a[..3] != b[..3])
        .count();
    assert!(
        differing_pixels > 2_000,
        "cutaway side-view must show thousands of newly visible prop pixels behind wall when Hi-Z is toggled off (got {differing_pixels})"
    );

    let val_err = pollster::block_on(scope.pop());
    assert!(
        val_err.is_none(),
        "Renderer GPU-driven bindless Hi-Z + freeze camera must emit zero validation errors: {val_err:?}"
    );
}
