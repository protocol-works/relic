//! Headless GPU and CPU integration tests for Wave 31A: demand-driven async mip streaming &
//! deterministic VRAM residency budgeting (`TextureStreamingConfig`, `TextureStreamingStats`).

use relic_core::glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DEFAULT_STREAMING_EVICT_AFTER_FRAMES,
    DEFAULT_STREAMING_MIN_RESIDENT_DIM, DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES,
    DEFAULT_STREAMING_VRAM_BUDGET_BYTES, DetailMap, DirectionalLight, Mesh, PerspectiveCamera,
    PlaneGeometry, Scene, StandardMaterial, Texture2D, TextureStreamingConfig,
    TextureStreamingStats, desired_mip_level, full_mip_level_count, mip_extent,
    projected_texture_footprint_px,
};
use relic_render::{
    EmbeddedViewport, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TaaConfig,
    TargetFormats, TextureBudget, ViewportPool, WarmBudget, wgpu,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Builds a `512 × 512` sRGB texture with distinct solid colors per mip tier so rendered pixels
/// directly reveal which mip level is resident on the GPU:
/// - Level `0` (`512 × 512`): pure Green (`[0, 255, 0, 255]`)
/// - Level `1` (`256 × 256`): pure Blue  (`[0, 0, 255, 255]`)
/// - Levels `2..` (`128 × 128` down to `1 × 1`): pure Red (`[255, 0, 0, 255]`)
fn mip_colored_texture_512() -> Texture2D {
    let base_w = 512_u32;
    let base_h = 512_u32;
    let total = full_mip_level_count(base_w, base_h);
    let base = [0_u8, 255, 0, 255].repeat((base_w * base_h) as usize);
    let mut mips = Vec::with_capacity((total - 1) as usize);
    for level in 1..total {
        let (mw, mh) = mip_extent(base_w, base_h, level);
        let color = if level == 1 {
            [0_u8, 0, 255, 255]
        } else {
            [255_u8, 0, 0, 255]
        };
        mips.push(color.repeat((mw * mh) as usize));
    }
    Texture2D::from_rgba8(base_w, base_h, base).with_mip_levels(mips)
}

fn center_pixel(rgba: &[u8], w: u32, h: u32) -> [u8; 4] {
    let idx = ((h / 2) * w + (w / 2)) as usize * 4;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

/// Checks that `channel` (`0 = R`, `1 = G`, `2 = B`) clearly dominates after AgX display
/// tone-mapping (which intentionally introduces ~`70..105` inset crosstalk into off-channels).
fn is_dominant_primary(px: [u8; 4], channel: usize) -> bool {
    let dom = px[channel];
    let c1 = px[(channel + 1) % 3];
    let c2 = px[(channel + 2) % 3];
    dom > 200 && dom > c1.saturating_add(80) && dom > c2.saturating_add(80)
}

#[test]
fn config_builders_and_mip_math_are_deterministic_and_default_off() {
    let default_cfg = TextureStreamingConfig::default();
    assert!(!default_cfg.enabled);
    assert_eq!(
        default_cfg.vram_budget_bytes,
        DEFAULT_STREAMING_VRAM_BUDGET_BYTES
    );
    assert_eq!(
        default_cfg.max_upload_bytes_per_frame,
        DEFAULT_STREAMING_UPLOAD_BUDGET_BYTES
    );
    assert_eq!(
        default_cfg.min_resident_dim,
        DEFAULT_STREAMING_MIN_RESIDENT_DIM
    );
    assert_eq!(
        default_cfg.evict_after_frames,
        DEFAULT_STREAMING_EVICT_AFTER_FRAMES
    );

    let configured = TextureStreamingConfig::new()
        .with_enabled(true)
        .with_vram_budget_bytes(64 * 1024 * 1024)
        .with_max_upload_bytes_per_frame(1024 * 1024)
        .with_min_resident_dim(0)
        .with_evict_after_frames(120);
    assert!(configured.enabled);
    assert_eq!(configured.vram_budget_bytes, 64 * 1024 * 1024);
    assert_eq!(configured.max_upload_bytes_per_frame, 1024 * 1024);
    assert_eq!(configured.min_resident_dim, 1);
    assert_eq!(configured.evict_after_frames, 120);

    let cam = PerspectiveCamera::new(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 400.0)
        .look_at(Vec3::ZERO, Vec3::NEG_Z)
        .into_camera();
    let fp_near = projected_texture_footprint_px(&cam, Vec3::new(0.0, 0.0, -2.0), 1.0, 720.0);
    let fp_far = projected_texture_footprint_px(&cam, Vec3::new(0.0, 0.0, -90.0), 1.0, 720.0);
    assert_eq!(desired_mip_level(1024, 1024, fp_near), 0);
    assert!(desired_mip_level(1024, 1024, fp_far) >= 3);
}

#[test]
fn default_disabled_streaming_uploads_full_resolution_immediately_on_frame_one() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    assert!(!renderer.texture_streaming().enabled);

    let mut scene = Scene::new().with_background(0x000000);
    let tex = scene.add_texture(mip_colored_texture_512());
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(4.0, 4.0, 0.2),
        StandardMaterial::emissive_hex(0xffffff, 1.5)
            .with_roughness(1.0)
            .with_albedo_map(tex)
            .with_emissive_map(tex),
    ));
    let cam = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 0.45), Vec3::ZERO)
        .into_camera();

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let px = center_pixel(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
        64,
        64,
    );
    assert!(
        is_dominant_primary(px, 1),
        "default (disabled) streaming must sample full-res green level 0 on frame 1, got {px:?}"
    );
    let full_bytes: u64 = (0..full_mip_level_count(512, 512))
        .map(|l| {
            let (w, h) = mip_extent(512, 512, l);
            u64::from(w) * u64::from(h) * 4
        })
        .sum();
    assert_eq!(
        renderer.texture_streaming_stats(),
        TextureStreamingStats {
            resident_bytes: full_bytes,
            budget_bytes: 0,
            pending_promotions: 0,
            promoted_this_frame: 0,
            demoted_this_frame: 0,
            tail_only_textures: 0,
            uploaded_bytes_this_frame: 0,
        }
    );
}

#[test]
fn first_sight_uploads_tail_then_incrementally_promotes_mips_on_still_camera() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (64_u32, 64_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // `256 x 256` RGBA8 level costs 262,144 B; `512 x 512` costs 1,048,576 B.
    // Setting `max_upload_bytes_per_frame = 300_000` forces step-by-step promotion:
    // Frame 1: 128x128 tail (Red) -> Frame 2: 256x256 (Blue) -> Frame 3: 512x512 (Green).
    renderer.set_texture_streaming(
        TextureStreamingConfig::enabled()
            .with_min_resident_dim(128)
            .with_max_upload_bytes_per_frame(300_000)
            .with_vram_budget_bytes(16 * 1024 * 1024),
    );

    let mut scene = Scene::new().with_background(0x000000);
    let tex = scene.add_texture(mip_colored_texture_512());
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(4.0, 4.0, 0.2),
        StandardMaterial::emissive_hex(0xffffff, 1.5)
            .with_roughness(1.0)
            .with_albedo_map(tex)
            .with_emissive_map(tex),
    ));
    // Close enough that `64x64` render target magnifies `512x512` (`lod = 0`, sampling resident mip 0).
    let cam = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 0.45), Vec3::ZERO)
        .into_camera();

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Frame 1: First sight uploads only the `128 x 128` tail (`87,380` B).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let s1 = renderer.texture_streaming_stats();
    assert_eq!(s1.tail_only_textures, 1);
    assert_eq!(s1.promoted_this_frame, 0);
    assert_eq!(s1.pending_promotions, 1);
    assert_eq!(s1.resident_bytes, 87_380);
    let px1 = center_pixel(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("frame 1"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px1, 0),
        "frame 1 must sample 128x128 tail (Red), got {px1:?}"
    );

    // Frame 2 (still camera with OpaqueReuse active): promotes 128 -> 256 (`262,144` B <= 300 KB).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let s2 = renderer.texture_streaming_stats();
    assert_eq!(s2.promoted_this_frame, 1);
    assert_eq!(s2.tail_only_textures, 0);
    assert_eq!(s2.pending_promotions, 1, "still desires 512x512");
    assert_eq!(s2.uploaded_bytes_this_frame, 256 * 256 * 4);
    assert_eq!(s2.resident_bytes, 349_524);
    let px2 = center_pixel(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("frame 2"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px2, 2),
        "frame 2 must sample newly promoted 256x256 mip (Blue), got {px2:?}"
    );

    // Frame 3: single-step forward progress promotes 256 -> 512 (`1,048,576` B).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let s3 = renderer.texture_streaming_stats();
    assert_eq!(s3.promoted_this_frame, 1);
    assert_eq!(s3.pending_promotions, 0);
    assert_eq!(s3.tail_only_textures, 0);
    assert_eq!(s3.resident_bytes, 1_398_100);
    let px3 = center_pixel(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("frame 3"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px3, 1),
        "frame 3 must sample full-resolution 512x512 mip (Green), got {px3:?}"
    );

    // Frames 4 & 5: zero churn once converged, and opaque render bundles replay cleanly.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let s5 = renderer.texture_streaming_stats();
    assert_eq!(s5.promoted_this_frame, 0);
    assert_eq!(s5.demoted_this_frame, 0);
    assert_eq!(s5.pending_promotions, 0);
    assert!(renderer.stats().render_bundle_replays > 0);

    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "zero wgpu validation errors"
    );
}

#[test]
fn distant_textures_stay_tail_only_and_upload_budget_throttles_multi_texture_promotions() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, 320, 240, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // Each `512 x 512` raw texture promotion to level 0 costs `1,048,576` B (~1.05 MB).
    // A `1_200_000` B per-frame cap allows at most ONE full promotion per frame.
    renderer.set_texture_streaming(
        TextureStreamingConfig::enabled()
            .with_min_resident_dim(128)
            .with_max_upload_bytes_per_frame(1_200_000)
            .with_vram_budget_bytes(32 * 1024 * 1024),
    );

    let mut scene = Scene::new()
        .with_ambient_light(AmbientLight::new(0xffffff, 0.8))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.9, 0.4), 1.0));

    let t_near_1 = scene.add_texture(Texture2D::checkerboard(512, 16, 0xffeedd, 0x223344));
    let t_near_2 = scene.add_texture(Texture2D::checkerboard(512, 16, 0xddeeff, 0x332244));
    let t_near_3 = scene.add_texture(Texture2D::checkerboard(512, 16, 0xddffee, 0x443322));
    let t_far = scene.add_texture(Texture2D::checkerboard(512, 16, 0xffffaa, 0x111122));

    // Three close cubes + one far cube 120 m away (screen footprint < 40 px <= 128 tail).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(1.2),
            StandardMaterial::default().with_albedo_map(t_near_1),
        )
        .with_xyz(-1.2, 0.0, -2.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(1.2),
            StandardMaterial::default().with_albedo_map(t_near_2),
        )
        .with_xyz(0.0, 0.0, -2.3),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(1.2),
            StandardMaterial::default().with_albedo_map(t_near_3),
        )
        .with_xyz(1.2, 0.0, -2.6),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(1.0),
            StandardMaterial::default().with_albedo_map(t_far),
        )
        .with_xyz(0.0, 1.0, -120.0),
    );

    let cam = PerspectiveCamera::new(65.0_f32.to_radians(), 320.0 / 240.0, 0.1, 300.0)
        .look_at(Vec3::ZERO, Vec3::NEG_Z)
        .into_camera();

    // Frame 1: all 4 upload at 128x128 tail; only the 3 close ones want promotion.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let s1 = renderer.texture_streaming_stats();
    assert_eq!(s1.tail_only_textures, 4);
    assert_eq!(s1.pending_promotions, 3);
    assert_eq!(s1.promoted_this_frame, 0);

    // Frames 2, 3, 4: strictly 1 close texture promotes to 512x512 per frame; far stays tail-only!
    for expected_pending in [2_u32, 1, 0] {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
        let st = renderer.texture_streaming_stats();
        assert_eq!(st.promoted_this_frame, 1);
        assert_eq!(st.pending_promotions, expected_pending);
        assert!(st.uploaded_bytes_this_frame <= 1_200_000);
    }

    let final_stats = renderer.texture_streaming_stats();
    assert_eq!(
        final_stats.tail_only_textures, 1,
        "distant mesh texture must remain at its 128x128 tail"
    );
    assert_eq!(final_stats.pending_promotions, 0);
}

#[test]
fn vram_budget_deterministically_demotes_cold_textures_and_evicts_past_idle_horizon() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (64_u32, 64_u32);
    let formats = TargetFormats::single_sample();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    // One full `512 x 512` mip chain = `1,398,100` B; two full chains = `2,796,200` B.
    // A `2,000,000` B budget holds at most ONE full-res `512 x 512` texture + tails (`87,380` B).
    let budget_bytes = 2_000_000_u64;
    renderer.set_texture_streaming(
        TextureStreamingConfig::enabled()
            .with_min_resident_dim(128)
            .with_vram_budget_bytes(budget_bytes)
            .with_max_upload_bytes_per_frame(4 * 1024 * 1024)
            .with_evict_after_frames(3),
    );

    let mut scene = Scene::new().with_background(0x000000);
    let tex_a = scene.add_texture(mip_colored_texture_512());
    let tex_b = scene.add_texture(mip_colored_texture_512());
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(4.0, 4.0, 0.2),
            StandardMaterial::emissive_hex(0xffffff, 1.5)
                .with_roughness(1.0)
                .with_albedo_map(tex_a)
                .with_emissive_map(tex_a),
        )
        .with_xyz(-20.0, 0.0, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(4.0, 4.0, 0.2),
            StandardMaterial::emissive_hex(0xffffff, 1.5)
                .with_roughness(1.0)
                .with_albedo_map(tex_b)
                .with_emissive_map(tex_b),
        )
        .with_xyz(20.0, 0.0, 0.0),
    );

    let cam_a = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 50.0)
        .look_at(Vec3::new(-20.0, 0.0, 0.45), Vec3::new(-20.0, 0.0, 0.0))
        .into_camera();
    let cam_b = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 50.0)
        .look_at(Vec3::new(20.0, 0.0, 0.45), Vec3::new(20.0, 0.0, 0.0))
        .into_camera();
    let cam_empty = PerspectiveCamera::new(60.0_f32.to_radians(), 1.0, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 100.0, 0.0), Vec3::new(0.0, 100.0, -10.0))
        .into_camera();

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // 1. View A for 2 frames -> A promotes to full `512 x 512` (Green).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_a, &target);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_a, &target);
    assert_eq!(renderer.texture_streaming_stats().resident_bytes, 1_398_100);
    let px_a = center_pixel(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("read A"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px_a, 1),
        "A should be Green (512x512): {px_a:?}"
    );

    // 2. Cut to B: frame 3 uploads B's tail (`1,398,100 + 87,380 <= 2,000,000`);
    //    frame 4 promotes B to `512 x 512` AND demotes cold A back to its `128 x 128` tail!
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    let sb = renderer.texture_streaming_stats();
    assert_eq!(sb.promoted_this_frame, 1);
    assert_eq!(sb.demoted_this_frame, 1);
    assert_eq!(sb.tail_only_textures, 1);
    assert!(
        sb.resident_bytes <= budget_bytes,
        "resident_bytes ({}) must respect budget ({budget_bytes})",
        sb.resident_bytes
    );
    assert_eq!(sb.resident_bytes, renderer.stats().texture_bytes);
    let px_b = center_pixel(
        &target.read_rgba(&gpu.device, &gpu.queue).expect("read B"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px_b, 1),
        "B should be Green (512x512): {px_b:?}"
    );

    // 3. Look back at A for 1 frame (before A's 3-frame eviction horizon expires!):
    //    A's GPU-copied `128 x 128` tail renders immediately (Red), then promotes on next frame.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_a, &target);
    let px_a_tail = center_pixel(
        &target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read A demoted tail"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px_a_tail, 0),
        "demoted A must render immediately from its GPU-copied 128x128 tail (Red), got {px_a_tail:?}"
    );
    assert_eq!(renderer.texture_streaming_stats().pending_promotions, 1);

    //    Next frame on A promotes A back to `512 x 512` (Green) and demotes cold B to its tail.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_a, &target);
    let px_a_repromoted = center_pixel(
        &target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read A repromoted"),
        w,
        h,
    );
    assert!(
        is_dominant_primary(px_a_repromoted, 1),
        "A must re-promote to 512x512 (Green) on second frame back in view, got {px_a_repromoted:?}"
    );

    // 4. Dynamically tighten `vram_budget_bytes` in place to `300_000` B (fits two `87,380` B
    //    tails = `174,760` B, below the `436,904` B needed for `256 x 256` + tail): high-res A
    //    immediately demotes back to its `128 x 128` tail without dropping cached tails.
    renderer.set_texture_streaming(renderer.texture_streaming().with_vram_budget_bytes(300_000));
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_a, &target);
    let stight = renderer.texture_streaming_stats();
    assert_eq!(stight.demoted_this_frame, 1);
    assert!(stight.resident_bytes <= 300_000);
    assert_eq!(stight.tail_only_textures, 2);

    // 5. Look at empty sky past `evict_after_frames = 3`: all unused textures evict to 0 bytes.
    for _ in 0..5 {
        renderer.render(&gpu.device, &gpu.queue, &scene, &cam_empty, &target);
    }
    let sevicted = renderer.texture_streaming_stats();
    assert_eq!(sevicted.resident_bytes, 0);
    assert_eq!(sevicted.tail_only_textures, 0);
    assert_eq!(renderer.stats().cached_textures, 0);

    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "zero wgpu validation errors"
    );
}

#[test]
fn normal_maps_detail_maps_texture_budget_and_embedded_viewport_compose_cleanly() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (96_u32, 72_u32);

    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.5))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.9, 0.5), 1.4));

    let albedo = scene.add_texture(Texture2D::checkerboard(512, 16, 0xe8d8c0, 0x384454));
    let normal = scene.add_texture(Texture2D::normal_wave(512, 6.0, 0.75));
    let detail = scene.add_texture(Texture2D::checkerboard(256, 8, 0x909090, 0x707070));
    let small_icon = scene.add_texture(Texture2D::checkerboard(64, 4, 0xffffff, 0x000000));

    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(8.0, 8.0),
        StandardMaterial::default()
            .with_albedo_map(albedo)
            .with_normal_map(normal)
            .with_detail_map(DetailMap::new(detail)),
    ));
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(0.8),
            StandardMaterial::default().with_albedo_map(small_icon),
        )
        .with_xyz(0.0, 0.5, 0.0),
    );

    let cam = PerspectiveCamera::new(60.0_f32.to_radians(), w as f32 / h as f32, 0.1, 80.0)
        .look_at(Vec3::new(0.0, 2.2, 3.2), Vec3::ZERO)
        .into_camera();

    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Drive through EmbeddedViewport + ViewportPool with PostFX + TAA + TextureBudget(256).
    let mut pool = ViewportPool::new();
    pool.set_default_post_processing(Some(
        PostProcessConfig::default().with_taa(TaaConfig::new()),
    ));
    pool.set_texture_budget(TextureBudget::new().with_max_texture_dim(256));
    let stream_cfg = TextureStreamingConfig::enabled()
        .with_min_resident_dim(64)
        .with_vram_budget_bytes(8 * 1024 * 1024)
        .with_max_upload_bytes_per_frame(2 * 1024 * 1024);
    pool.set_texture_streaming(stream_cfg);
    assert_eq!(pool.texture_streaming(), stream_cfg);

    let dest_fmt = pool.formats().color;

    // Frame 1: `albedo` (512), `normal` (512), and linear `detail` (256) upload at 64x64 tail (3
    // tail-only textures), while `small_icon` (64x64 <= min_resident_dim) is already whole!
    pool.begin_frame();
    let mut enc1 = gpu.device.create_command_encoder(&Default::default());
    pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut enc1,
        &scene,
        &cam,
        (w, h),
        dest_fmt,
    );
    gpu.queue.submit([enc1.finish()]);

    let vp = pool.viewport(1).expect("slot 1 allocated");
    assert_eq!(vp.texture_streaming(), stream_cfg);
    let st1 = vp.texture_streaming_stats();
    assert_eq!(pool.slot_texture_streaming_stats(1), Some(st1));
    assert_eq!(
        st1.tail_only_textures, 3,
        "albedo + normal + linear detail are tail-only; 64x64 icon is whole"
    );
    assert_eq!(st1.pending_promotions, 3);
    assert_eq!(st1.promoted_this_frame, 0);

    // Frame 2: all 3 promote up to the `TextureBudget` cap (`256 x 256`), leaving 0 pending!
    pool.begin_frame();
    let mut enc2 = gpu.device.create_command_encoder(&Default::default());
    pool.encode_slot(
        1,
        &gpu.device,
        &gpu.queue,
        &mut enc2,
        &scene,
        &cam,
        (w, h),
        dest_fmt,
    );
    gpu.queue.submit([enc2.finish()]);

    let st2 = pool.slot_texture_streaming_stats(1).expect("slot 1 stats");
    assert_eq!(st2.promoted_this_frame, 3);
    assert_eq!(st2.pending_promotions, 0);
    assert_eq!(st2.tail_only_textures, 0);
    assert!(st2.resident_bytes <= stream_cfg.vram_budget_bytes);

    // Verify warm_scene with streaming enabled also uploads low-res tails on a fresh viewport.
    let mut fresh_vp = EmbeddedViewport::new(&gpu.device);
    fresh_vp.set_texture_streaming(stream_cfg);
    let warm = fresh_vp.warm_scene(&gpu.device, &gpu.queue, &scene, WarmBudget::unlimited());
    assert!(warm.complete);
    assert_eq!(fresh_vp.texture_streaming_stats().tail_only_textures, 3);

    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "zero wgpu validation errors across normal, detail, budget, and TAA passes"
    );
}
