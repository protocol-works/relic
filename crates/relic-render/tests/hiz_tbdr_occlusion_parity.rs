//! Wave 9 Track 9A integration & PSNR parity tests:
//! - TBDR-aware opaque tier partitioning (`Solid` -> `AlphaToCoverage` -> `AlphaMaskDiscard`) and
//!   coarse front-to-back depth bucketing (`depth_prepass` on and off, `1×` and `4×` MSAA),
//! - GPU-driven two-phase `HiZPyramid` whole-draw `instance_count = 0 | N` 8-corner world-AABB
//!   occlusion culling across multi-draw architectural rooms,
//! - Automatic GPU-driven two-phase `HiZPyramid` per-instance compaction for large auto-instanced
//!   `Scene::meshes` batches (`GpuOcclusionConfig::default()`),
//! - Zero-popping first-frame disocclusion on camera strafes and cuts with `PSNR > 55 dB` parity
//!   against unculled CPU rendering,
//! - Strict `wgpu::Features::empty()` + `wgpu::Limits::downlevel_defaults()` (`4` storage buffers)
//!   WebGPU validation compliance.

#![forbid(unsafe_code)]

#[cfg(feature = "compute")]
use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(feature = "compute")]
use std::time::Instant;

#[cfg(feature = "compute")]
use relic_core::InstancedMesh;
use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, Geometry, Lod, Mesh, PlaneGeometry, Scene,
    SphereGeometry, StandardMaterial, Texture2D, Transform, sphere_mesh, torus_mesh,
};
use relic_render::{
    EffectComposer, GpuContext, GpuOcclusionConfig, OffscreenTarget, PostProcessConfig, Renderer,
    SsrConfig, TargetFormats,
};
#[cfg(feature = "compute")]
use relic_render::{GpuContextOptions, GpuTimingDetail};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Computes RGB Peak Signal-to-Noise Ratio (`dB`) between two RGBA8 frames (`99.0` when bit-exact).
fn psnr_rgb_db(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let pixels = (a.len() / 4).max(1);
    let mut sq_sum = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = u64::from(pa[c].abs_diff(pb[c]));
            sq_sum += d * d;
        }
    }
    if sq_sum == 0 {
        return 99.0;
    }
    let mse = (sq_sum as f64) / ((pixels * 3) as f64);
    10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
}

fn assert_psnr_above(label: &str, actual: &[u8], reference: &[u8], min_db: f64) -> f64 {
    let db = psnr_rgb_db(actual, reference);
    assert!(
        db > min_db,
        "{label}: PSNR {db:.2} dB fell below required {min_db:.1} dB parity threshold"
    );
    db
}

fn lattice_cutout_texture() -> Texture2D {
    let size = 32_u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let solid = (x % 8) < 4 || (y % 8) < 4;
            rgba.extend_from_slice(&[215, 185, 95, if solid { 255 } else { 0 }]);
        }
    }
    Texture2D::from_rgba8(size, size, rgba)
}

#[test]
fn whole_draw_two_phase_hiz_culls_multi_draw_rooms_and_disoccludes_above_55db() {
    let Some(ctx) = gpu() else { return };
    let (w, h) = (320_u32, 192_u32);
    let formats = TargetFormats {
        samples: 4,
        ..TargetFormats::default()
    };
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut scene = Scene::new()
        .with_background(0x090d15)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.30))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.75, -0.82, 0.30), 1.6).with_cast_shadow(true),
        );
    let lattice = scene.add_texture(lattice_cutout_texture());

    // Floor + large solid foreground occluder wall (`z = -4.0`, width `6.0`, height `7.0`).
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(90.0, 90.0),
            StandardMaterial::dielectric_hex(0x6e7684, 0.75),
        )
        .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(6.0, 7.0, 0.9),
            StandardMaterial::clearcoat_paint(0x3b4454, 0.45, 0.08),
        )
        .with_transform(Transform::from_xyz(0.0, 3.5, -4.0)),
    );

    // 36 distinct custom MeshData draws (`~9,200` tris each => `~331,000` tris across `36` draws,
    // automatically exceeding default `min_opaque_draws = 24` and `min_opaque_triangles = 200_000`)
    // placed behind the wall (`z = -10..-14`), plus 6 distinct foreground sculptures (`z = -1.6`).
    for i in 0..36_usize {
        let col = (i % 9) as f32 - 4.0;
        let row = ((i / 9) % 4) as f32;
        let unique_mesh = Arc::new(torus_mesh(0.24, 0.09, 32, 48));
        let mat = if i % 6 == 5 {
            // Non-solid cutout draw behind the wall: must ALSO be culled against `cur_hiz`!
            StandardMaterial::dielectric_hex(0xffffff, 0.45)
                .with_albedo_map(lattice)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(i % 12 == 5)
                .with_double_sided(true)
        } else {
            StandardMaterial::dielectric_hex(0xe0485a, 0.35 + (i % 4) as f32 * 0.1)
        };
        scene.add_mesh(
            Mesh::new(Geometry::Custom(unique_mesh), mat).with_transform(
                Transform::from_xyz(col * 0.56, 0.8 + row * 0.65, -10.5 - (i % 3) as f32 * 1.4)
                    .with_rotation(Quat::from_rotation_y(i as f32 * 0.25)),
            ),
        );
    }
    for i in 0..6_usize {
        let x = (i as f32 - 2.5) * 0.72;
        let fg_mesh = Arc::new(sphere_mesh(0.24, 24, 32));
        scene.add_mesh(
            Mesh::new(Geometry::Custom(fg_mesh), StandardMaterial::gold()).with_xyz(x, 1.15, -1.6),
        );
    }

    let aspect = w as f32 / h as f32;
    let cam_front = Camera::perspective(
        Vec3::new(0.0, 2.2, 6.0),
        Vec3::new(0.0, 2.2, -10.0),
        Vec3::Y,
        0.78,
        aspect,
        0.2,
        120.0,
    );
    let cam_strafe = Camera::perspective(
        Vec3::new(5.4, 2.2, 5.4),
        Vec3::new(1.6, 2.2, -10.0),
        Vec3::Y,
        0.78,
        aspect,
        0.2,
        120.0,
    );
    let cam_cut_behind = Camera::perspective(
        Vec3::new(0.0, 2.5, -22.0),
        Vec3::new(0.0, 2.0, -10.0),
        Vec3::Y,
        0.82,
        aspect,
        0.2,
        120.0,
    );

    let gpu_target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let cpu_target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let mut gpu_r = Renderer::new(&ctx.device, formats);
    let mut cpu_r = Renderer::new(&ctx.device, formats);
    cpu_r.set_gpu_culling(false);

    // Frame 1 (cold Frame-0 front-bucket Hi-Z seed) & Frame 2 (two-phase steady state).
    for f in 0..3 {
        gpu_r.render(&ctx.device, &ctx.queue, &scene, &cam_front, &gpu_target);
        cpu_r.render(&ctx.device, &ctx.queue, &scene, &cam_front, &cpu_target);
        let g = gpu_target.read_rgba(&ctx.device, &ctx.queue).unwrap();
        let c = cpu_target.read_rgba(&ctx.device, &ctx.queue).unwrap();
        assert_psnr_above(&format!("whole-draw front frame {f}"), &g, &c, 55.0);
    }

    #[cfg(feature = "compute")]
    if gpu_r.gpu_culling() {
        let occ = gpu_r
            .read_gpu_occlusion_stats(&ctx.device, &ctx.queue)
            .expect("occlusion stats readback");
        assert!(
            occ.culled_draws >= 34,
            "expected >= 34 of 36 wall-occluded room draws to be Hi-Z culled, got {occ:?}"
        );
        assert!(
            occ.early_visible_draws >= 7,
            "expected wall + 6 foreground sculptures visible in Phase 1, got {occ:?}"
        );
    }

    // Smooth camera strafe: Phase 2 must disocclude newly revealed back-room Tori on the VERY FIRST
    // moved frame with zero popping (`PSNR > 55 dB`).
    gpu_r.render(&ctx.device, &ctx.queue, &scene, &cam_strafe, &gpu_target);
    cpu_r.render(&ctx.device, &ctx.queue, &scene, &cam_strafe, &cpu_target);
    #[cfg(feature = "compute")]
    if gpu_r.gpu_culling() {
        let occ_strafe = gpu_r
            .read_gpu_occlusion_stats(&ctx.device, &ctx.queue)
            .expect("strafe occlusion stats");
        assert!(
            occ_strafe.late_disoccluded_draws > 0,
            "Phase 2 must catch newly disoccluded draws on first strafe frame: {occ_strafe:?}"
        );
        assert!(
            occ_strafe.culled_draws > 0,
            "still-covered draws behind wall must remain culled during strafe: {occ_strafe:?}"
        );
    }
    let g_strafe = gpu_target.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let c_strafe = cpu_target.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let strafe_psnr =
        assert_psnr_above("whole-draw strafe disocclusion", &g_strafe, &c_strafe, 55.0);
    eprintln!("whole-draw strafe disocclusion PSNR = {strafe_psnr:.2} dB");

    // Abrupt camera teleport behind the wall: all 36 draws immediately visible, PSNR > 55 dB.
    gpu_r.render(
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam_cut_behind,
        &gpu_target,
    );
    cpu_r.render(
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam_cut_behind,
        &cpu_target,
    );
    let g_cut = gpu_target.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let c_cut = cpu_target.read_rgba(&ctx.device, &ctx.queue).unwrap();
    assert_psnr_above("whole-draw camera cut behind wall", &g_cut, &c_cut, 55.0);

    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[test]
fn auto_instanced_large_mesh_batch_hiz_compacts_instances_and_matches_postfx_above_55db() {
    let Some(ctx) = gpu() else { return };
    let (w, h) = (320_u32, 192_u32);
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut scene = Scene::new()
        .with_background(0x080b12)
        .with_ambient_light(AmbientLight::new(0xc0d4ff, 0.28))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, -0.82, -0.25), 1.5).with_cast_shadow(true),
        );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(100.0, 100.0),
            StandardMaterial::dielectric_hex(0x6d7480, 0.68),
        )
        .with_cast_shadow(false),
    );
    // Large opaque foreground wall (`z = -4.2`, `6.4 x 7.0`).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(6.4, 7.0, 0.8),
            StandardMaterial::dielectric_hex(0x3f4756, 0.52),
        )
        .with_xyz(0.0, 3.5, -4.2),
    );

    // 320 individual `Scene::add_mesh` nodes sharing `SphereGeometry(0.32, 24)` (`~1,152` tris/mesh
    // => `368,640` tris in ONE auto-instanced batch > `200,000` default threshold!):
    // - `256` hidden behind the wall (`z = -10..-16`, `x in [-2.1, +2.1]`)
    // - `64` visible in front of / flanking the wall (`z = -1.8`, `x in [-2.6, +2.6]`).
    let mat = StandardMaterial::metal_hex(0xd8b46a, 0.26);
    let geom = SphereGeometry::new(0.26, 24);
    for i in 0..256_usize {
        let col = (i % 16) as f32 - 7.5;
        let row = ((i / 16) % 4) as f32;
        let layer = (i / 64) as f32;
        scene.add_mesh(Mesh::new(geom.clone(), mat).with_xyz(
            col * 0.26,
            0.65 + row * 0.62,
            -10.0 - layer * 1.8,
        ));
    }
    for i in 0..64_usize {
        let col = (i % 16) as f32 - 7.5;
        let row = (i / 16) as f32;
        scene.add_mesh(Mesh::new(geom.clone(), mat).with_xyz(col * 0.34, 0.65 + row * 0.68, -1.8));
    }
    // Also add TBDR tier-1 (`alpha_to_coverage`) and tier-2 (`alpha_cutoff` + dithered `Lod`) draws.
    let lattice = scene.add_texture(lattice_cutout_texture());
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.4, 1.8, 0.08),
            StandardMaterial::default()
                .with_albedo_map(lattice)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(true),
        )
        .with_xyz(-2.9, 1.0, -2.6),
    );
    scene.add_lod(
        Lod::new(StandardMaterial::dielectric_hex(0x7ac7a9, 0.4))
            .add_level(0.0, SphereGeometry::new(0.45, 16))
            .add_level(9.5, BoxGeometry::cube(0.75))
            .with_cross_fade(0.45)
            .with_xyz(2.9, 1.0, -3.4),
    );

    let aspect = w as f32 / h as f32;
    let cam_front = Camera::perspective(
        Vec3::new(0.0, 2.2, 6.2),
        Vec3::new(0.0, 2.0, -10.0),
        Vec3::Y,
        0.78,
        aspect,
        0.2,
        120.0,
    );
    let cam_strafe = Camera::perspective(
        Vec3::new(5.3, 2.2, 5.6),
        Vec3::new(1.4, 2.0, -10.0),
        Vec3::Y,
        0.78,
        aspect,
        0.2,
        120.0,
    );

    // Render through full HDR EffectComposer (SSAO + Bloom + SSR + FXAA) to exercise both the main
    // HDR pass and the SSR surface prepass over auto-batch and whole-draw indirect draws!
    let out_formats = TargetFormats::single_sample();
    let gpu_out = OffscreenTarget::new(&ctx.device, w, h, out_formats);
    let cpu_out = OffscreenTarget::new(&ctx.device, w, h, out_formats);
    let post = PostProcessConfig::default().with_ssr(SsrConfig::new().with_enabled(true));
    let mut gpu_comp = EffectComposer::with_config(&ctx.device, w, h, 4, post);
    let mut cpu_comp = EffectComposer::with_config(&ctx.device, w, h, 4, post);
    let mut gpu_r = Renderer::new(&ctx.device, gpu_comp.hdr_target().formats());
    let mut cpu_r = Renderer::new(&ctx.device, cpu_comp.hdr_target().formats());
    cpu_r.set_gpu_culling(false);

    for _ in 0..2 {
        gpu_r.render_with_composer(
            &mut gpu_comp,
            &ctx.device,
            &ctx.queue,
            &scene,
            &cam_front,
            &gpu_out,
        );
        cpu_r.render_with_composer(
            &mut cpu_comp,
            &ctx.device,
            &ctx.queue,
            &scene,
            &cam_front,
            &cpu_out,
        );
    }

    #[cfg(feature = "compute")]
    if gpu_r.gpu_culling() {
        let occ = gpu_r
            .read_gpu_occlusion_stats(&ctx.device, &ctx.queue)
            .expect("auto-batch occlusion stats");
        assert!(
            occ.culled_instances >= 240,
            "expected >= 240 of 256 hidden auto-instanced spheres behind wall to be Hi-Z culled, got {occ:?}"
        );
        assert!(
            occ.early_visible_instances >= 64,
            "expected >= 64 foreground spheres to survive Phase 1, got {occ:?}"
        );
    }

    let g_front = gpu_out.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let c_front = cpu_out.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let front_psnr = assert_psnr_above("auto-batch + SSR front", &g_front, &c_front, 55.0);

    // Strafe camera: disoccludes hidden spheres on the first moved frame without popping!
    gpu_r.render_with_composer(
        &mut gpu_comp,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam_strafe,
        &gpu_out,
    );
    cpu_r.render_with_composer(
        &mut cpu_comp,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam_strafe,
        &cpu_out,
    );
    #[cfg(feature = "compute")]
    if gpu_r.gpu_culling() {
        let occ_s = gpu_r
            .read_gpu_occlusion_stats(&ctx.device, &ctx.queue)
            .expect("auto-batch strafe stats");
        assert!(
            occ_s.late_disoccluded_instances > 0,
            "Phase 2 must catch disoccluded auto-batch instances on first strafe frame: {occ_s:?}"
        );
    }
    let g_strafe = gpu_out.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let c_strafe = cpu_out.read_rgba(&ctx.device, &ctx.queue).unwrap();
    let strafe_psnr = assert_psnr_above("auto-batch + SSR strafe", &g_strafe, &c_strafe, 55.0);
    eprintln!(
        "auto-batch + EffectComposer (SSAO+Bloom+SSR+FXAA) PSNR: front={front_psnr:.2} dB, strafe={strafe_psnr:.2} dB"
    );

    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[test]
fn downlevel_webgpu_limits_and_features_empty_run_two_phase_hiz_without_validation_errors() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        return;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("hiz-tbdr-downlevel-4-storage"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        ..Default::default()
    })) else {
        return;
    };
    let err_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.9));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(6.0, 6.0, 0.6),
            StandardMaterial::dielectric_hex(0x445066, 0.5),
        )
        .with_xyz(0.0, 0.0, -3.0),
    );
    // 20 auto-instanced boxes + 8 distinct custom meshes behind the wall under `aggressive()` config.
    for i in 0..20_usize {
        let k = i as i32;
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::cube(0.35),
                StandardMaterial::dielectric_hex(0x66aaee, 0.4),
            )
            .with_xyz((hash(k, 0) - 0.5) * 2.5, (hash(k, 1) - 0.5) * 2.5, -8.0),
        );
    }
    for i in 0..8_usize {
        let custom = Arc::new(sphere_mesh(0.25, 10, 14));
        scene.add_mesh(
            Mesh::new(Geometry::Custom(custom), StandardMaterial::gold()).with_xyz(
                (i as f32 - 3.5) * 0.4,
                0.0,
                -9.5,
            ),
        );
    }

    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&device, 128, 96, formats);
    let mut renderer = Renderer::new(&device, formats);
    renderer.set_gpu_occlusion_config(GpuOcclusionConfig::aggressive());

    for step in 0..4 {
        let x = if step == 2 { 4.2 } else { 0.0 };
        let cam = Camera::perspective(
            Vec3::new(x, 0.0, 4.0),
            Vec3::new(0.0, 0.0, -8.0),
            Vec3::Y,
            0.8,
            128.0 / 96.0,
            0.2,
            50.0,
        );
        renderer.render(&device, &queue, &scene, &cam, &target);
    }

    assert!(
        pollster::block_on(err_scope.pop()).is_none(),
        "two-phase whole-draw + auto-batch Hi-Z must execute with zero validation errors under Features::empty() + Limits::downlevel_defaults()"
    );
}

#[cfg(feature = "compute")]
fn median_and_p90(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let med = if n.is_multiple_of(2) {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    } else {
        s[n / 2]
    };
    let p90 = s[((n - 1) * 90) / 100];
    (med, p90)
}

#[cfg(feature = "compute")]
#[test]
fn paired_hiz_tbdr_detailed_timings_and_occlusion_benchmark() {
    let opts = GpuContextOptions::new()
        .with_compute(true)
        .with_gpu_timings(true);
    let Ok(ctx) = GpuContext::headless_with(opts) else {
        eprintln!("skipping GPU benchmark: no adapter");
        return;
    };
    if !relic_render::supports_compute(&ctx.device) {
        return;
    }

    let (w, h) = if cfg!(debug_assertions) {
        (640_u32, 360_u32)
    } else {
        (2560_u32, 1440_u32)
    };
    let (warmup, frames) = if cfg!(debug_assertions) {
        (3_usize, 4_usize)
    } else {
        (10_usize, 28_usize)
    };
    let aspect = w as f32 / h as f32;

    // --- Workload 1: Multi-Draw Architectural Rooms + TBDR Cutouts (144 distinct custom meshes) ---
    let mut arch_scene = Scene::new()
        .with_background(0x0b0f18)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.80, 0.38), 2.3).with_csm(3, 60.0),
        );
    arch_scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(90.0, 90.0),
            StandardMaterial::dielectric_hex(0x28303d, 0.45),
        )
        .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
    );
    // Solid foreground courtyard walls (coarse depth bucket 0-1).
    arch_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(22.0, 9.0, 0.8),
            StandardMaterial::dielectric_hex(0x454e5e, 0.55),
        )
        .with_xyz(0.0, 4.5, -4.5),
    );
    let lattice = arch_scene.add_texture(lattice_cutout_texture());
    for i in 0..8_usize {
        let x = (i as f32 - 3.5) * 1.4;
        arch_scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(1.1, 2.2),
                StandardMaterial::dielectric_hex(0x8bc995, 0.5)
                    .with_albedo_map(lattice)
                    .with_alpha_cutoff(0.5)
                    .with_alpha_to_coverage(true),
            )
            .with_xyz(x, 1.4, -3.6),
        );
        arch_scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(1.1, 2.2),
                StandardMaterial::dielectric_hex(0xd99b66, 0.5)
                    .with_albedo_map(lattice)
                    .with_alpha_cutoff(0.5),
            )
            .with_xyz(x, 1.4, -6.2),
        );
    }
    // 128 distinct custom-geometry high-poly rooms/sculptures behind the wall + 16 in front.
    for i in 0..128_usize {
        let custom = Arc::new(torus_mesh(0.34 + (i % 5) as f32 * 0.015, 0.12, 40, 64));
        let col = (i % 16) as f32 - 7.5;
        let row = ((i / 16) % 4) as f32;
        let layer = (i / 64) as f32;
        arch_scene.add_mesh(
            Mesh::new(
                Geometry::Custom(custom),
                StandardMaterial::metal_hex(0xd8a858, 0.24),
            )
            .with_xyz(col * 0.85, 0.8 + row * 1.35, -9.0 - layer * 4.0),
        );
    }
    for i in 0..16_usize {
        let custom = Arc::new(torus_mesh(0.26, 0.09, 32, 48));
        let col = (i % 8) as f32 - 3.5;
        let row = (i / 8) as f32;
        arch_scene.add_mesh(
            Mesh::new(
                Geometry::Custom(custom),
                StandardMaterial::dielectric_hex(0x5fa8f5, 0.3),
            )
            .with_xyz(col * 0.9, 0.75 + row * 1.3, -2.4),
        );
    }
    let arch_cam = Camera::perspective(
        Vec3::new(0.0, 2.2, 4.2),
        Vec3::new(0.0, 2.0, -10.0),
        Vec3::Y,
        0.82,
        aspect,
        0.2,
        90.0,
    );

    // --- Workload 2: Auto-Instanced High-Poly Scene::meshes Batch (1,024 props: 896 hidden + 128 front) ---
    let mut auto_scene = Scene::new()
        .with_background(0x0b0f18)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.40, 0.82, 0.40), 2.3).with_csm(3, 60.0),
        );
    auto_scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(90.0, 90.0),
            StandardMaterial::dielectric_hex(0x28303d, 0.45),
        )
        .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
    );
    auto_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(22.0, 9.0, 0.8),
            StandardMaterial::dielectric_hex(0x454e5e, 0.55),
        )
        .with_xyz(0.0, 4.5, -4.5),
    );
    let shared_hi_poly = Geometry::Custom(Arc::new(torus_mesh(0.22, 0.08, 28, 36)));
    let gold_mat = StandardMaterial::metal_hex(0xe2b262, 0.22);
    for i in 0..896_usize {
        let col = (i % 32) as f32 - 15.5;
        let row = ((i / 32) % 7) as f32;
        let layer = (i / 224) as f32;
        auto_scene.add_mesh(Mesh::new(shared_hi_poly.clone(), gold_mat).with_xyz(
            col * 0.44,
            0.6 + row * 0.82,
            -8.5 - layer * 2.5,
        ));
    }
    for i in 0..128_usize {
        let col = (i % 32) as f32 - 15.5;
        let row = (i / 32) as f32;
        auto_scene.add_mesh(Mesh::new(shared_hi_poly.clone(), gold_mat).with_xyz(
            col * 0.24,
            0.6 + row * 0.72,
            -2.2,
        ));
    }

    // --- Workload 3: 50,000 InstancedMesh Courtyard ---
    let mut inst_scene = Scene::new()
        .with_background(0x0b0f18)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.40, 0.82, 0.40), 2.3).with_csm(3, 80.0),
        );
    inst_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(26.0, 11.0, 1.0),
            StandardMaterial::dielectric_hex(0x454e5e, 0.55),
        )
        .with_xyz(0.0, 4.5, -5.0),
    );
    let mut insts = Vec::with_capacity(50_000);
    for i in 0..48_500_i32 {
        let x = (hash(i, 10) - 0.5) * 18.0;
        let y = hash(i, 11) * 7.5 + 0.3;
        let z = -8.0 - hash(i, 12) * 55.0;
        insts.push(Transform::from_xyz(x, y, z));
    }
    for i in 0..1_500_i32 {
        let x = (hash(i, 20) - 0.5) * 7.0;
        let y = hash(i, 21) * 3.8 + 0.3;
        let z = -1.8 - hash(i, 22) * 2.2;
        insts.push(Transform::from_xyz(x, y, z));
    }
    inst_scene.add_instanced_mesh(InstancedMesh::from_transforms(
        SphereGeometry::new(0.16, 12),
        StandardMaterial::dielectric_hex(0x6fb1f5, 0.35),
        insts,
    ));

    let post = PostProcessConfig::default();
    let out_fmt = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let gpu_out = OffscreenTarget::new(&ctx.device, w, h, out_fmt);
    let cpu_out = OffscreenTarget::new(&ctx.device, w, h, out_fmt);

    for (name, scene, base_cam, pan_amp) in [
        (
            "1a. Multi-Draw Arch Rooms (144 draws + 16 cutouts, static)",
            &arch_scene,
            arch_cam,
            0.0_f32,
        ),
        (
            "1b. Multi-Draw Arch Rooms (144 draws + 16 cutouts, moving)",
            &arch_scene,
            arch_cam,
            1.6_f32,
        ),
        (
            "2a. Auto-Instanced High-Poly Scene::meshes (1,024 props, static)",
            &auto_scene,
            arch_cam,
            0.0_f32,
        ),
        (
            "2b. Auto-Instanced High-Poly Scene::meshes (1,024 props, moving)",
            &auto_scene,
            arch_cam,
            1.6_f32,
        ),
        (
            "3. 50k InstancedMesh Courtyard + 3-CSM Shadows (moving)",
            &inst_scene,
            arch_cam,
            1.8_f32,
        ),
    ] {
        let mut gpu_comp = EffectComposer::with_config(&ctx.device, w, h, 4, post);
        let mut cpu_comp = EffectComposer::with_config(&ctx.device, w, h, 4, post);
        let mut gpu_r = Renderer::new(&ctx.device, gpu_comp.hdr_target().formats());
        let mut cpu_r = Renderer::new(&ctx.device, cpu_comp.hdr_target().formats());
        cpu_r.set_gpu_culling(false);
        gpu_r.set_gpu_timing_detail(&ctx.queue, GpuTimingDetail::Detailed);
        gpu_r.set_gpu_timings(&ctx.queue, true);
        cpu_r.set_gpu_timing_detail(&ctx.queue, GpuTimingDetail::Detailed);
        cpu_r.set_gpu_timings(&ctx.queue, true);

        let mut gpu_ms = Vec::with_capacity(frames);
        let mut cpu_ms = Vec::with_capacity(frames);
        let mut gpu_passes: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
        let mut cpu_passes: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
        let mut gpu_totals = Vec::new();
        let mut cpu_totals = Vec::new();
        let mut last_g_frame = 0;
        let mut last_c_frame = 0;

        // Interleave baseline vs GPU+HiZ frame-by-frame to eliminate background contention skew.
        for f in 0..(warmup + frames) {
            let mut cam = base_cam;
            if pan_amp > 0.0 {
                cam.eye.x = (f as f32 * 0.14).sin() * pan_amp;
            }
            let cam = &cam;
            let tc = Instant::now();
            let mut enc_c = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            cpu_r.encode_with_composer(
                &mut cpu_comp,
                &ctx.device,
                &ctx.queue,
                &mut enc_c,
                scene,
                cam,
                &cpu_out,
            );
            ctx.queue.submit([enc_c.finish()]);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            let dt_c = tc.elapsed().as_secs_f64() * 1000.0;

            let tg = Instant::now();
            let mut enc_g = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            gpu_r.encode_with_composer(
                &mut gpu_comp,
                &ctx.device,
                &ctx.queue,
                &mut enc_g,
                scene,
                cam,
                &gpu_out,
            );
            ctx.queue.submit([enc_g.finish()]);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            let dt_g = tg.elapsed().as_secs_f64() * 1000.0;

            if f >= warmup {
                cpu_ms.push(dt_c);
                gpu_ms.push(dt_g);
                if let Some(t) = cpu_r.gpu_timings().filter(|t| t.frame() > last_c_frame) {
                    last_c_frame = t.frame();
                    for &(p, ms) in t.passes() {
                        cpu_passes.entry(p).or_default().push(ms);
                    }
                    cpu_totals.push(t.total_ms());
                }
                if let Some(t) = gpu_r.gpu_timings().filter(|t| t.frame() > last_g_frame) {
                    last_g_frame = t.frame();
                    for &(p, ms) in t.passes() {
                        gpu_passes.entry(p).or_default().push(ms);
                    }
                    gpu_totals.push(t.total_ms());
                }
            }
        }

        let occ = gpu_r
            .read_gpu_occlusion_stats(&ctx.device, &ctx.queue)
            .expect("occlusion stats");
        let g_img = gpu_out.read_rgba(&ctx.device, &ctx.queue).unwrap();
        let c_img = cpu_out.read_rgba(&ctx.device, &ctx.queue).unwrap();
        let psnr = assert_psnr_above(name, &g_img, &c_img, 55.0);

        let (c_med, c_p90) = median_and_p90(&cpu_ms);
        let (g_med, g_p90) = median_and_p90(&gpu_ms);
        let (c_gpu_sum, _) = median_and_p90(&cpu_totals);
        let (g_gpu_sum, _) = median_and_p90(&gpu_totals);
        eprintln!(
            "\n[{name} @ {w}x{h} 4xMSAA] PSNR={psnr:.2} dB\n  Unculled : median {c_med:7.3} ms (p90 {c_p90:7.3} ms) | GPU sum {c_gpu_sum:7.3} ms | draws={} tris={}\n  Hi-Z+TBDR: median {g_med:7.3} ms (p90 {g_p90:7.3} ms) | GPU sum {g_gpu_sum:7.3} ms | speedup {:.2}x (GPU {:.2}x)\n  Occlusion: draws culled {}/{} (early {}, late {}) | instances culled {}/{} (early {}, late {})",
            cpu_r.stats().draw_calls,
            cpu_r.stats().triangles,
            c_med / g_med.max(1e-6),
            c_gpu_sum / g_gpu_sum.max(1e-6),
            occ.culled_draws,
            occ.submitted_draws,
            occ.early_visible_draws,
            occ.late_disoccluded_draws,
            occ.culled_instances,
            occ.submitted_instances,
            occ.early_visible_instances,
            occ.late_disoccluded_instances,
        );
        for pass_name in [
            "depth prepass",
            "hiz:early",
            "gpu_cull:early",
            "hiz:refresh",
            "gpu_cull:late",
            "scene:opaque",
            "scene",
        ] {
            let cm = cpu_passes.get(pass_name).map(|v| median_and_p90(v).0);
            let gm = gpu_passes.get(pass_name).map(|v| median_and_p90(v).0);
            if cm.is_some() || gm.is_some() {
                eprintln!(
                    "    pass {pass_name:<18}: unculled={:7.3} ms -> hiz+tbdr={:7.3} ms",
                    cm.unwrap_or(0.0),
                    gm.unwrap_or(0.0),
                );
            }
        }
    }
}
