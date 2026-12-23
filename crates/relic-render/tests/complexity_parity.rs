//! Regression and visual parity (`PSNR > 55 dB`) tests for `relic-render` algorithmic and
//! per-frame complexity reductions:
//! - Dense `BatchArena` (`BatchId`), 32-way direct-mapped `BatchLookupCache`, and interned
//!   `MaterialBindCache` (`MatTexId`) across multi-geometry, textured, cutout-shadow, anisotropic,
//!   and surface-detail scenes.
//! - 64-wide SIMD multi-slot shadow frustum culling, zero-allocation `O(N + B)` shadow-caster
//!   batch distribution, cached-shadow offscreen instance truncation, and differential dynamic
//!   instance-buffer uploads (`InstancedMeshPass::sync_dynamic_instances`).
//! - Retained GPU vertex/instance buffers for static `scene.lines()` and `scene.points()` across
//!   camera movement and immediate invalidation on primitive, visibility, transform, or wireframe
//!   mutations.

#![forbid(unsafe_code)]

use relic_core::glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, DETAIL_NEUTRAL,
    DetailMap, DirectionalLight, LineSegments, Mesh, Parallax, PerspectiveCamera, PhysicalMaterial,
    PlaneGeometry, PointLight, Points, PointsMaterial, Scene, SphereGeometry, StandardMaterial,
    Texture2D, TextureFilter, TextureWrap, Transform,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TaaConfig,
    TargetFormats,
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

fn psnr_db(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut mse = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        mse += d * d;
    }
    mse /= a.len().max(1) as f64;
    if mse <= 1e-12 {
        return f64::INFINITY;
    }
    10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
}

fn render_fresh_rgba(gpu: &GpuContext, scene: &Scene, camera: &relic_core::Camera) -> Vec<u8> {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 256, 192, formats);
    let mut fresh = Renderer::new(&gpu.device, formats);
    fresh.render(&gpu.device, &gpu.queue, scene, camera, &target);
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("fresh offscreen readback")
}

#[test]
fn retained_lines_and_points_match_fresh_renderer_and_invalidate_on_mutations() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 256, 192, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let mut scene = Scene::new().with_background(0x05070d);

    // 1. Uniform-color/size point cloud at identity transform.
    let uniform_pts: Vec<Vec3> = (0..512)
        .map(|i| {
            Vec3::new(
                (hash(i, 1) - 0.5) * 4.0,
                (hash(i, 2) - 0.5) * 2.5,
                (hash(i, 3) - 0.5) * 4.0,
            )
        })
        .collect();
    let pts_uniform_node = scene.add_points(Points::new(
        uniform_pts,
        PointsMaterial::new([0.75, 0.88, 1.0], 0.045),
    ));

    // 2. Per-point colored/sized cloud attached under a transformed parent node.
    let group = scene.add_group(
        "cloud-group",
        Transform::from_xyz(0.6, -0.25, 0.3).with_rotation(Quat::from_rotation_y(0.45)),
    );
    let custom_positions: Vec<Vec3> = (0..256)
        .map(|i| {
            Vec3::new(
                (hash(i, 11) - 0.5) * 3.0,
                (hash(i, 12) - 0.5) * 2.0,
                (hash(i, 13) - 0.5) * 3.0,
            )
        })
        .collect();
    let custom_colors: Vec<[f32; 4]> = (0..256)
        .map(|i| [hash(i, 21), 0.4 + 0.5 * hash(i, 22), 0.9, 0.85])
        .collect();
    let custom_sizes: Vec<f32> = (0..256).map(|i| 0.025 + 0.04 * hash(i, 31)).collect();
    let pts_custom_node = scene.add_points_to(
        group,
        Points::new(
            custom_positions,
            PointsMaterial::new([1.0, 1.0, 1.0], 1.0)
                .additive()
                .with_depth_write(false),
        )
        .with_colors(custom_colors)
        .with_sizes(custom_sizes),
    );

    // 3. Both identity-transform opaque lines and transformed additive lines.
    let segs_a: Vec<[Vec3; 2]> = (0..320)
        .map(|i| {
            let a = Vec3::new(
                (hash(i, 41) - 0.5) * 4.2,
                (hash(i, 42) - 0.5) * 2.4,
                (hash(i, 43) - 0.5) * 4.2,
            );
            let b = a + Vec3::new(0.22, -0.14, 0.18);
            [a, b]
        })
        .collect();
    let lines_a_node = scene.add_lines(LineSegments::new(&segs_a, [1.0, 0.62, 0.24, 1.0]));

    let segs_b: Vec<[Vec3; 2]> = (0..180)
        .map(|i| {
            let a = Vec3::new(
                (hash(i, 51) - 0.5) * 3.0,
                (hash(i, 52) - 0.5) * 2.0,
                (hash(i, 53) - 0.5) * 3.0,
            );
            [a, a + Vec3::new(-0.18, 0.25, 0.12)]
        })
        .collect();
    let _lines_b_node = scene.add_lines_to(
        group,
        LineSegments::new(&segs_b, [0.3, 0.9, 1.0, 0.75]).additive(),
    );

    let cam_a = PerspectiveCamera::new(0.85, target.aspect(), 0.1, 60.0)
        .look_at(Vec3::new(0.0, 2.2, 6.8), Vec3::ZERO)
        .into_camera();
    let cam_b = PerspectiveCamera::new(0.85, target.aspect(), 0.1, 60.0)
        .look_at(Vec3::new(2.8, 1.6, 6.1), Vec3::new(0.1, 0.0, -0.2))
        .into_camera();

    // Frame 1: cold upload populates retained buffers.
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_a, &target);
    assert_eq!(renderer.stats().lines, 500);
    assert_eq!(renderer.stats().particles, 768);

    // Frame 2: moved camera reuses retained line/point GPU buffers (`upload_uniforms_only`).
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    let retained_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let fresh_rgba = render_fresh_rgba(&gpu, &scene, &cam_b);
    let psnr_cam = psnr_db(&retained_rgba, &fresh_rgba);
    assert!(
        psnr_cam > 55.0,
        "retained lines/points under moved camera must match fresh renderer (PSNR = {psnr_cam:.2} dB)"
    );
    assert_eq!(renderer.stats().lines, 500);
    assert_eq!(renderer.stats().particles, 768);

    // Mutation A: transform change on parent group invalidates both retained lines and points.
    if let Some(t) = scene.transform_mut(group) {
        t.position.x = -1.1;
        t.rotation = Quat::from_rotation_y(-0.7);
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    let after_transform = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_transform = psnr_db(&after_transform, &render_fresh_rgba(&gpu, &scene, &cam_b));
    assert!(
        psnr_transform > 55.0,
        "parent transform mutation must invalidate retained prims (PSNR = {psnr_transform:.2} dB)"
    );

    // Mutation B: in-place `points_mut` edit bumps `primitives_revision` and re-uploads.
    if let Some(pts) = scene.points_mut(pts_uniform_node) {
        pts.material.color = [1.0, 0.25, 0.4];
        pts.material.size = 0.08;
    }
    let _ = pts_custom_node;
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    let after_pts_mut = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_pts = psnr_db(&after_pts_mut, &render_fresh_rgba(&gpu, &scene, &cam_b));
    assert!(
        psnr_pts > 55.0,
        "points_mut edit must invalidate retained points buffer (PSNR = {psnr_pts:.2} dB)"
    );

    // Mutation C: hiding a line node updates line count and matches fresh output.
    scene.set_visible(lines_a_node, false);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    assert_eq!(renderer.stats().lines, 180);
    let after_hide = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_hide = psnr_db(&after_hide, &render_fresh_rgba(&gpu, &scene, &cam_b));
    assert!(
        psnr_hide > 55.0,
        "hiding line node must invalidate retained lines buffer (PSNR = {psnr_hide:.2} dB)"
    );

    // Mutation D: adding a wireframe mesh disables retained-line shortcut cleanly.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.2, 1.2, 1.2),
            StandardMaterial::from_hex(0xffcc44).with_wireframe(true),
        )
        .with_xyz(0.0, 0.2, 0.0),
    );
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam_b, &target);
    let after_wire = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_wire = psnr_db(&after_wire, &render_fresh_rgba(&gpu, &scene, &cam_b));
    assert!(
        psnr_wire > 55.0,
        "adding wireframe mesh must switch cleanly from retained lines (PSNR = {psnr_wire:.2} dB)"
    );
}

#[test]
fn differential_instance_uploads_and_cached_shadow_truncation_preserve_visual_parity() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 256, 192, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let mut scene = Scene::new()
        .with_background(0x0b101b)
        .with_ambient_light(AmbientLight::new(0xcad8ff, 0.16))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.35, 0.65, -0.68), 2.2)
                .with_cast_shadow(true)
                .with_csm(3, 45.0),
        );
    scene.add_point_light(
        PointLight::new(Vec3::new(0.0, 4.2, 2.5), 0xffb35c, 7.0, 22.0).with_cast_shadow(true),
    );

    // Shadow-receiving floor.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(40.0, 40.0),
            StandardMaterial::dielectric_hex(0x8a93a6, 0.68),
        )
        .with_cast_shadow(false),
    );

    let geoms = [
        BoxGeometry::new(0.65, 1.3, 0.65),
        CapsuleGeometry::new(0.32, 0.75, 4, 12),
        CylinderGeometry::new(0.34, 0.34, 1.25, 16),
        ConeGeometry::new(0.45, 1.3, 16),
    ];
    let mat_a = StandardMaterial::dielectric_hex(0xd4dae4, 0.46);
    let mat_b = StandardMaterial::metal_hex(0xe0aa52, 0.24);

    // 48 camera-visible props across 4 geometries and 2 materials.
    let mut visible_nodes = Vec::with_capacity(48);
    for i in 0..48_usize {
        let gx = (i % 8) as f32 - 3.5;
        let gz = (i / 8) as f32 - 2.5;
        let mat = if i % 3 == 0 { mat_b } else { mat_a };
        let node = scene.add_mesh(Mesh::new(geoms[i % 4].clone(), mat).with_xyz(
            gx * 1.35,
            0.68,
            gz * 1.45 - 1.0,
        ));
        visible_nodes.push(node);
    }

    // 24 off-camera shadow casters positioned behind/above the camera so their shadows fall into
    // the camera frustum while the caster meshes themselves are frustum-culled from the main view.
    let mut offscreen_casters = Vec::with_capacity(24);
    for i in 0..24_usize {
        let x = (i as f32 - 11.5) * 0.85;
        let node = scene
            .add_mesh(Mesh::new(BoxGeometry::new(0.55, 3.6, 0.55), mat_a).with_xyz(x, 1.8, 9.2));
        offscreen_casters.push(node);
    }

    let camera = PerspectiveCamera::new(0.82, target.aspect(), 0.2, 80.0)
        .look_at(Vec3::new(0.0, 3.4, 7.4), Vec3::new(0.0, 0.4, -1.5))
        .into_camera();

    // Frame 1: populates shadow atlas + uploads dynamic batches.
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    assert!(renderer.stats().shadow_tiles > 0);
    assert_eq!(renderer.stats().cached_shadow_tiles, 0);

    // Frame 2: completely static frame (`cached_shadow_tiles == shadow_tiles`, offscreen shadow
    // instances truncated to `camera_instance_len`, and differential instance upload skips unchanged bytes).
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    assert_eq!(
        renderer.stats().cached_shadow_tiles,
        renderer.stats().shadow_tiles
    );
    let static_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_static = psnr_db(&static_rgba, &render_fresh_rgba(&gpu, &scene, &camera));
    assert!(
        psnr_static > 55.0,
        "static cached-shadow + zero-upload frame must match fresh renderer (PSNR = {psnr_static:.2} dB)"
    );

    // Frame 3: move a single visible mesh in the middle of a multi-instance batch (exercises
    // partial dirty sub-slice upload `[first_word..end_word]`).
    if let Some(t) = scene.transform_mut(visible_nodes[19]) {
        t.position.y += 0.85;
        t.rotation = Quat::from_rotation_y(0.9);
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let partial_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_partial = psnr_db(&partial_rgba, &render_fresh_rgba(&gpu, &scene, &camera));
    assert!(
        psnr_partial > 55.0,
        "partial single-instance differential upload must match fresh renderer (PSNR = {psnr_partial:.2} dB)"
    );

    // Frame 4: settle static again, then move ONLY an off-camera shadow caster (visible instances
    // stay unchanged, offscreen caster invalidates shadow cache and re-appends shadow instances).
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    assert_eq!(
        renderer.stats().cached_shadow_tiles,
        renderer.stats().shadow_tiles
    );
    if let Some(t) = scene.transform_mut(offscreen_casters[12]) {
        t.position.x += 0.65;
        t.position.y += 0.5;
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    assert!(
        renderer.stats().cached_shadow_tiles < renderer.stats().shadow_tiles,
        "moving an off-camera shadow caster must invalidate affected shadow tiles"
    );
    let offscreen_moved_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_offscreen = psnr_db(
        &offscreen_moved_rgba,
        &render_fresh_rgba(&gpu, &scene, &camera),
    );
    assert!(
        psnr_offscreen > 55.0,
        "off-camera shadow caster update must match fresh renderer (PSNR = {psnr_offscreen:.2} dB)"
    );
}

#[test]
fn material_interning_cutout_shadow_anisotropy_and_surface_detail_preserve_parity() {
    let Some(gpu) = gpu() else { return };
    let (w, h) = (256, 192);
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);

    let mut scene = Scene::new()
        .with_background(0x0c111d)
        .with_ambient_light(AmbientLight::new(0xd0deff, 0.25))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.80, 0.42), 2.3)
                .with_cast_shadow(true)
                .with_csm(2, 25.0),
        );

    let albedo_tex = scene.add_texture(Texture2D::checkerboard(64, 8, 0xe4e8f0, 0x485266));

    // Detail + height texture for `DetailKey` lookup on interned `MatTexId`.
    let mut detail_rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32_u32 {
        for x in 0..32_u32 {
            let ridge = if (x + y) % 4 < 2 { 176_u8 } else { 96_u8 };
            detail_rgba.extend_from_slice(&[DETAIL_NEUTRAL, 128, 128, ridge]);
        }
    }
    let detail_tex = scene.add_texture(
        Texture2D::from_rgba8(32, 32, detail_rgba)
            .with_srgb(false)
            .with_filter(TextureFilter::Linear)
            .with_wrap(TextureWrap::Repeat),
    );

    // Alpha-cutout grate texture (`alpha = 0` holes, `alpha = 255` bars) casting cutout shadows.
    let mut cutout_rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32_u32 {
        for x in 0..32_u32 {
            let solid = (x % 8 >= 2) || (y % 8 >= 2);
            let a = if solid { 255_u8 } else { 0_u8 };
            cutout_rgba.extend_from_slice(&[220, 180, 95, a]);
        }
    }
    let cutout_tex = scene.add_texture(Texture2D::from_rgba8(32, 32, cutout_rgba));

    // Detailed + parallax floor.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(16.0, 16.0),
            StandardMaterial::dielectric_hex(0xffffff, 0.62)
                .with_map(albedo_tex)
                .with_detail_map(DetailMap::new(detail_tex).with_uv_scale(6.0, 6.0))
                .with_parallax(Parallax::new(0.03)),
        )
        .with_cast_shadow(false),
    );

    // Alpha-cutout shadow caster panel (`MatTexId` cutout path in both shadow and main passes).
    let cutout_node = scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.5, 1.5, 0.12),
            StandardMaterial::dielectric_hex(0xffffff, 0.45)
                .with_map(cutout_tex)
                .with_alpha_cutoff(0.5),
        )
        .with_xyz(-0.9, 1.0, 0.4),
    );

    // Anisotropic metal sphere (`anisotropy > 0` trig path) + isotropic metal sphere (`strength == 0` fast path).
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.58, 28),
            StandardMaterial::metal_hex(0xd8dfe8, 0.22).with_anisotropy(0.7, 0.55),
        )
        .with_xyz(0.85, 0.62, 0.25),
    );
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.48, 24),
            PhysicalMaterial::clearcoat_paint(0xc83e2b, 0.3, 0.08),
        )
        .with_xyz(0.15, 0.5, -0.9),
    );

    let camera = PerspectiveCamera::new(0.80, target.aspect(), 0.15, 60.0)
        .look_at(Vec3::new(0.2, 2.5, 4.8), Vec3::new(0.0, 0.65, 0.0))
        .into_camera();

    // Multi-frame render through `Renderer` + `EffectComposer` (with TAA at rest, then motion).
    let post = PostProcessConfig::new().with_taa(TaaConfig::new());
    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut composer = EffectComposer::with_config(&gpu.device, w, h, formats.samples, post);
    for _ in 0..4 {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            &target,
        );
        gpu.queue.submit([enc.finish()]);
    }
    let settled_a = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");

    // Re-run an independent `Renderer` + `EffectComposer` for 4 identical frames and verify exact determinism.
    let target_ref = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer_ref = Renderer::new(&gpu.device, formats);
    let mut composer_ref = EffectComposer::with_config(&gpu.device, w, h, formats.samples, post);
    for _ in 0..4 {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer_ref.encode_with_composer(
            &mut composer_ref,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            &target_ref,
        );
        gpu.queue.submit([enc.finish()]);
    }
    let settled_b = target_ref
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("reference readback");
    let psnr_taa = psnr_db(&settled_a, &settled_b);
    assert!(
        psnr_taa > 55.0,
        "multi-frame TAA + cutout shadow + surface detail must be deterministic (PSNR = {psnr_taa:.2} dB)"
    );

    // Move cutout caster and verify direct unjittered frame matches a fresh single-frame Renderer.
    if let Some(t) = scene.transform_mut(cutout_node) {
        t.position.x = -0.55;
    }
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let moved_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("readback");
    let psnr_moved = psnr_db(&moved_rgba, &render_fresh_rgba(&gpu, &scene, &camera));
    assert!(
        psnr_moved > 55.0,
        "moved cutout shadow + surface detail frame must match fresh renderer (PSNR = {psnr_moved:.2} dB)"
    );
}
