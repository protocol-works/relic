//! Regression tests for 20-byte compressed `GpuVertex` (`Snorm16x2` octahedral normals +
//! `Float16x2` UVs), Forsyth vertex-cache optimization, in-place `InstanceBvh` refit, and
//! single-encoder offscreen consolidation.

use glam::{Mat4, Quat, Vec3};
use relic_core::{
    BoxGeometry, CubeCamera, DirectionalLight, Geometry, InstancedMesh, Mesh, MeshData,
    PerspectiveCamera, PlaneGeometry, RefreshPolicy, RenderTarget, Scene, ShaderMaterial,
    SphereGeometry, StandardMaterial, Texture2D, Transform, compute_acmr,
};
use relic_render::{
    F16_MAX, GpuContext, OffscreenTarget, Renderer, TargetFormats, decode_f16, decode_oct_snorm16,
    encode_f16, encode_oct_snorm16,
};

fn angular_error_rad(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    let chord = (dx * dx + dy * dy + dz * dz).sqrt();
    (2.0 * (0.5 * chord).min(1.0).asin()) as f32
}

#[test]
fn octahedral_normal_and_f16_uv_encoding_accuracy() {
    let mut max_err = 0.0_f32;
    let count = 2048_usize;
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..count {
        let y = 1.0 - (2.0 * i as f32 + 1.0) / count as f32;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f32;
        let unit = [theta.cos() * r, y, theta.sin() * r];
        let dec = decode_oct_snorm16(encode_oct_snorm16(unit));
        max_err = max_err.max(angular_error_rad(unit, dec));
    }
    assert!(
        max_err < 0.0003,
        "octahedral normal max angular error {max_err} rad exceeded 0.0003 rad"
    );

    for &uv in &[-F16_MAX, -512.0, -3.5, 0.0, 0.25, 0.5, 1.0, 12.75, F16_MAX] {
        let rt = decode_f16(encode_f16(uv));
        let tol = (uv.abs() * 1e-3).max(1e-4);
        assert!(
            (rt - uv).abs() <= tol,
            "f16 round-trip error for {uv}: got {rt}"
        );
    }
}

#[test]
fn forsyth_optimizer_improves_acmr_and_preserves_triangles() {
    let mut sphere = MeshData::unit_sphere(24, 32);
    let mut before_tris: Vec<[u16; 3]> = sphere.indices.as_chunks::<3>().0.to_vec();
    before_tris.sort_unstable();
    let acmr_before = compute_acmr(&sphere.indices, 16);

    sphere.optimize_vertex_cache();

    let mut after_tris: Vec<[u16; 3]> = sphere.indices.as_chunks::<3>().0.to_vec();
    after_tris.sort_unstable();
    let acmr_after = compute_acmr(&sphere.indices, 16);

    assert_eq!(before_tris, after_tris);
    assert!(
        acmr_after < acmr_before,
        "expected ACMR improvement: before={acmr_before:.3}, after={acmr_after:.3}"
    );
}

#[test]
fn instanced_bvh_in_place_refit_preserves_id_and_updates_bounds() {
    let mut matrices = Vec::with_capacity(96);
    for i in 0..96_usize {
        matrices.push(Mat4::from_translation(Vec3::new(
            (i % 12) as f32 * 2.0,
            0.0,
            (i / 12) as f32 * 2.0,
        )));
    }
    let mut mesh = InstancedMesh::from_matrices(
        BoxGeometry::new(1.0, 1.0, 1.0),
        StandardMaterial::default(),
        matrices,
    );
    let id_before = mesh.spatial_index().id();
    mesh.refit_matrices(|_, m| m.w_axis.y += 10.0);
    let bvh = mesh.spatial_index();
    assert_eq!(bvh.id(), id_before);
    let root = bvh.root_aabb().expect("non-empty bounds");
    assert!((root.min.y - 9.5).abs() < 1e-4 && (root.max.y - 10.5).abs() < 1e-4);
}

fn render_rgb(
    gpu: &GpuContext,
    scene: &Scene,
    camera: &relic_core::Camera,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let mut renderer = Renderer::new(&gpu.device, formats);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
    target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("offscreen readback")
}

#[test]
fn gpu_compressed_vertex_shading_cutout_shadow_and_shader_material_parity() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };

    // 1. Lit sphere (compressed Snorm16x2 normals) + ground plane + alpha-cutout shadow caster
    //    (verifying SHADOW_CUTOUT_VERTEX_ATTRS Float16x2 UV at offset 16).
    let mut scene = Scene::new().with_background(0x10141c);
    scene.add_directional_light(
        DirectionalLight::new(Vec3::new(-0.4, -1.0, -0.3), 3.5).with_cast_shadow(true),
    );

    // Checkerboard alpha texture for cutout shadow caster.
    let mut tex_bytes = vec![0_u8; 64 * 64 * 4];
    for y in 0..64_usize {
        for x in 0..64_usize {
            let opaque = ((x / 16) + (y / 16)) % 2 == 0;
            let idx = (y * 64 + x) * 4;
            tex_bytes[idx] = 230;
            tex_bytes[idx + 1] = 220;
            tex_bytes[idx + 2] = 200;
            tex_bytes[idx + 3] = if opaque { 255 } else { 0 };
        }
    }
    let cutout_tex = scene.add_texture(Texture2D::from_rgba8(64, 64, tex_bytes));

    let mut optimized_sphere = MeshData::unit_sphere(24, 32);
    optimized_sphere.optimize_vertex_cache();
    scene.add_mesh(
        Mesh::new(
            Geometry::from(optimized_sphere),
            StandardMaterial::from_hex(0xd8d8d8).with_roughness(0.55),
        )
        .with_xyz(-1.2, 1.0, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(2.2, 2.2),
            StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(cutout_tex)
                .with_alpha_cutoff(0.5)
                .with_double_sided(true),
        )
        .with_xyz(1.4, 2.2, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(14.0, 14.0),
            StandardMaterial::from_hex(0x90949c).with_roughness(0.85),
        )
        .with_xyz(0.0, 0.0, 0.0),
    );

    // Custom fragment-only ShaderMaterial visualizing decoded world normal + UV.
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.65, 24), StandardMaterial::default())
            .with_shader(ShaderMaterial::from_fragment(
                r#"
@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal) * 0.5 + vec3<f32>(0.5);
    return vec4<f32>(n.x, n.y, in.uv.x, 1.0);
}
"#,
            ))
            .with_xyz(0.0, 0.75, 1.8),
    );

    let camera = PerspectiveCamera::new(0.75, 1.0, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 3.2, 6.2), Vec3::new(0.0, 0.8, 0.0))
        .into();

    let pixels = render_rgb(&gpu, &scene, &camera, 128, 128);
    assert_eq!(pixels.len(), 128 * 128 * 4);

    // Verify the frame has rich shading variance (non-flat, non-black, non-clipped).
    let mut min_luma = 255_u32;
    let mut max_luma = 0_u32;
    for px in pixels.as_chunks::<4>().0 {
        let luma = (u32::from(px[0]) + u32::from(px[1]) + u32::from(px[2])) / 3;
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
    }
    assert!(
        max_luma > min_luma + 40,
        "expected visible PBR shading and normal/UV gradient, got luma range [{min_luma}, {max_luma}]"
    );
}

#[test]
fn gpu_single_encoder_nested_render_target_and_cube_probe() {
    let Ok(gpu) = GpuContext::headless() else {
        return;
    };

    // Nested scene for RenderTarget (shares the main frame CommandEncoder when no later
    // mid-frame submits exist).
    let mut sub_scene = Scene::new().with_background(0xd04020);
    sub_scene.add_directional_light(DirectionalLight::new(Vec3::new(0.0, -1.0, -0.5), 2.5));
    sub_scene.add_mesh(Mesh::new(
        SphereGeometry::new(0.8, 16),
        StandardMaterial::from_hex(0x40e060),
    ));

    let mut main_scene = Scene::new().with_background(0x080a0e);
    main_scene.add_directional_light(DirectionalLight::new(Vec3::new(-0.3, -1.0, -0.4), 2.5));
    let sub_cam =
        PerspectiveCamera::new(0.8, 1.0, 0.1, 20.0).look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO);
    let rt_id = main_scene.add_render_target(
        RenderTarget::new(64, 64, sub_cam)
            .with_scene(sub_scene)
            .with_refresh(RefreshPolicy::EveryFrame),
    );
    main_scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(3.0, 3.0),
            StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(rt_id.texture())
                .with_emissive_map(rt_id.texture())
                .with_emissive(1.0)
                .with_double_sided(true),
        )
        .with_transform(
            Transform::from_xyz(0.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        ),
    );

    let cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into();
    let pixels = render_rgb(&gpu, &main_scene, &cam, 64, 64);
    let center = (32 * 64 + 32) * 4;
    let g = pixels[center + 1];
    let b = pixels[center + 2];
    assert!(
        g > b + 20,
        "expected green sphere from nested RenderTarget at center, got RGB=({}, {}, {})",
        pixels[center],
        g,
        b
    );

    // CubeCamera probe bake folded into face 5's encoder.
    let mut probe_scene = Scene::new().with_background(0x3060c0);
    probe_scene.add_directional_light(DirectionalLight::new(Vec3::new(0.0, -1.0, -0.4), 2.0));
    let probe_id = probe_scene.add_cube_camera(
        CubeCamera::new(Vec3::ZERO)
            .with_resolution(32)
            .with_refresh(RefreshPolicy::Once),
    );
    probe_scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(1.0, 20),
            StandardMaterial::from_hex(0xffffff)
                .with_metallic(1.0)
                .with_roughness(0.1),
        )
        .with_env_probe(probe_id),
    );
    let probe_pixels = render_rgb(&gpu, &probe_scene, &cam, 64, 64);
    let center_r = probe_pixels[center];
    let center_b = probe_pixels[center + 2];
    assert!(
        center_b > center_r + 15,
        "expected metallic sphere to reflect blue CubeCamera probe, got RGB=({}, {}, {})",
        center_r,
        probe_pixels[center + 1],
        center_b
    );
}
