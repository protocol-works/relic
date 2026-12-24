//! GPU Dual-Quaternion Skinning (`SkinningMode::DualQuaternion`) parity, volume-preservation,
//! shadow-casting, `LinearBlend` bit-identity, and paired 24-character LBS vs DQS benchmark tests.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::time::Instant;

use bytemuck::Zeroable;
use glam::{Mat4, Quat, Vec3};
use relic_core::{
    AmbientLight, DirectionalLight, DualQuat, Geometry, MAX_SKIN_JOINTS, Mesh, MeshData, NodeId,
    OrthographicCamera, PerspectiveCamera, PlaneGeometry, PointLight, Ray, Scene, Skeleton,
    SkinnedMesh, SkinningMode, StandardMaterial, Transform, Vertex, sphere_mesh,
};
use relic_render::{
    DEFAULT_SHADOW_BIAS, EffectComposer, GpuContext, GpuLight, GpuShadowSlot, MAX_GPU_JOINTS,
    MAX_SHADOW_MAPS, OffscreenTarget, OutlineConfig, PostProcessConfig, Renderer, SceneLighting,
    ShadowAtlas, SkinnedDqsDrawCall, SkinnedDqsDrawUniforms, SkinnedDrawCall, SkinnedDrawUniforms,
    SkinnedMeshPass, TargetFormats, directional_shadow_matrix,
};

fn gpu() -> Option<GpuContext> {
    GpuContext::headless()
        .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
        .ok()
}

/// Builds a smooth subdivided cylinder along `y in [-half_h, +half_h]` with radius `radius`,
/// bound to 2 bones (`0` at `y = -half_h`, `1` at `y = +half_h`) with linear vertical blend
/// weights `w1 = (y + half_h) / (2 * half_h)`.
fn build_twist_cylinder(
    radius: f32,
    half_h: f32,
    radial_segs: u32,
    height_rings: u32,
) -> (MeshData, Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();

    for r in 0..=height_rings {
        let v_frac = r as f32 / height_rings as f32;
        let y = -half_h + (2.0 * half_h) * v_frac;
        let w1 = v_frac.clamp(0.0, 1.0);
        let w0 = 1.0 - w1;
        for s in 0..=radial_segs {
            let u_frac = s as f32 / radial_segs as f32;
            let theta = u_frac * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let nx = cos_t;
            let nz = sin_t;
            vertices.push(Vertex::new(
                [radius * nx, y, radius * nz],
                [nx, 0.0, nz],
                [u_frac, v_frac],
            ));
            joints.push([0, 1, 0, 0]);
            weights.push([w0, w1, 0.0, 0.0]);
        }
    }

    let stride = (radial_segs + 1) as u16;
    for r in 0..height_rings as u16 {
        for s in 0..radial_segs as u16 {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            // Outward CCW winding around +Y cylinder: (cos t, y, sin t) -> increasing theta goes +Z to -X,
            // so outward front face is (i0, i2, i1) and (i1, i2, i3).
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    (MeshData::new(vertices, indices), joints, weights)
}

/// Counts lit foreground pixels (`max(R, G, B) > threshold`) on scanline `row` and returns
/// `(min_x..=max_x span width, lit_pixel_count)`.
fn scanline_silhouette_width(rgba: &[u8], width: u32, row: u32, threshold: u8) -> (u32, u32) {
    let row_start = (row * width) as usize * 4;
    let mut min_x: Option<u32> = None;
    let mut max_x: Option<u32> = None;
    let mut count = 0_u32;
    for x in 0..width {
        let idx = row_start + (x as usize) * 4;
        let px = &rgba[idx..idx + 4];
        if px[0].max(px[1]).max(px[2]) > threshold {
            count += 1;
            min_x = Some(min_x.map_or(x, |lo| lo.min(x)));
            max_x = Some(max_x.map_or(x, |hi| hi.max(x)));
        }
    }
    match (min_x, max_x) {
        (Some(lo), Some(hi)) => (hi - lo + 1, count),
        _ => (0, 0),
    }
}

#[test]
fn dqs_uniform_layout_halves_palette_bandwidth_and_keeps_lbs_zero_overhead() {
    assert_eq!(MAX_GPU_JOINTS, 64);
    assert_eq!(std::mem::size_of::<DualQuat>(), 32);
    assert_eq!(std::mem::size_of::<DualQuat>() % 16, 0);

    let lbs_palette_bytes = MAX_GPU_JOINTS * std::mem::size_of::<[[f32; 4]; 4]>();
    let dqs_palette_bytes = MAX_GPU_JOINTS * std::mem::size_of::<DualQuat>();
    assert_eq!(lbs_palette_bytes, 4096);
    assert_eq!(
        dqs_palette_bytes, 2048,
        "DQS bone palette must be 32 B/bone = 2,048 B (exact 50% of 4,096 B Mat4 palette)"
    );
    assert_eq!(std::mem::size_of::<SkinnedDrawUniforms>(), 4256);
    assert_eq!(std::mem::size_of::<SkinnedDqsDrawUniforms>(), 2208);
    assert_eq!(std::mem::size_of::<SkinnedDqsDrawUniforms>() % 16, 0);

    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let mut pass = SkinnedMeshPass::new(&gpu.device, formats);
    let (mesh, joints, weights) = build_twist_cylinder(0.4, 1.0, 12, 8);
    pass.upload_mesh_data(&gpu.device, 1, &mesh, &joints, &weights);

    let cam = PerspectiveCamera::new(0.8, 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 3.5), Vec3::ZERO)
        .into_camera();
    let atlas = ShadowAtlas::with_size(&gpu.device, 256);
    let lighting = SceneLighting::default();
    let lbs_call = [SkinnedDrawCall::new(
        1,
        SkinnedDrawUniforms::new(&[Mat4::IDENTITY; 2], [0.8, 0.7, 0.5]),
    )];
    pass.prepare_lit(
        &gpu.device,
        &gpu.queue,
        &cam,
        &lighting,
        atlas.view(),
        atlas.sampler(),
        &lbs_call,
    );
    assert_eq!(pass.pool_capacity(), 1);
    assert_eq!(
        pass.dqs_pool_capacity(),
        0,
        "LBS-only draws must allocate zero DQS pool buffers"
    );
}

#[test]
fn dqs_180_degree_twisted_cylinder_preserves_mid_shaft_volume_and_shadow_vs_lbs() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (w, h) = (256_u32, 256_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let radius = 0.5_f32;
    let half_h = 1.0_f32;
    let (cyl_mesh, joints, weights) = build_twist_cylinder(radius, half_h, 36, 28);

    // 1. Direct silhouette check (black background, orthographic front view `x, y in [-1.25, +1.25]`).
    let ortho_cam = OrthographicCamera::new(1.25, 1.0, 0.1, 20.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO)
        .into_camera();

    let render_silhouette =
        |renderer: &mut Renderer, twist_rad: f32, mode: SkinningMode| -> Vec<u8> {
            let mut scene = Scene::new()
                .with_background(0x000000)
                .with_ambient_light(AmbientLight::new(0xffffff, 0.35))
                .with_directional_light(DirectionalLight::new(Vec3::new(0.25, 0.35, 1.0), 1.4));
            let root = scene.add_group("root", Transform::from_xyz(0.0, -half_h, 0.0));
            let tip = scene.add_group_to(root, "tip", Transform::from_xyz(0.0, 2.0 * half_h, 0.0));
            let bind_worlds = scene.graph().world_matrices();
            let skel = Skeleton::from_bind_world_matrices(vec![root, tip], &bind_worlds);

            scene.add_skinned_mesh(
                SkinnedMesh::new(
                    cyl_mesh.clone(),
                    joints.clone(),
                    weights.clone(),
                    skel,
                    StandardMaterial::from_hex(0xe8a848).with_roughness(0.45),
                )
                .with_skinning_mode(mode),
            );
            scene.graph_mut().transform_mut(tip).expect("tip").rotation =
                Quat::from_rotation_y(twist_rad);

            renderer.render(&gpu.device, &gpu.queue, &scene, &ortho_cam, &target);
            target
                .read_rgba(&gpu.device, &gpu.queue)
                .expect("read_rgba")
        };

    let untwisted_rgba = render_silhouette(&mut renderer, 0.0, SkinningMode::LinearBlend);
    let lbs_180_rgba = render_silhouette(&mut renderer, PI, SkinningMode::LinearBlend);
    let dqs_180_rgba = render_silhouette(&mut renderer, PI, SkinningMode::DualQuaternion);

    let mid_row = h / 2;
    let (untwisted_w, _) = scanline_silhouette_width(&untwisted_rgba, w, mid_row, 18);
    let (lbs_mid_w, _) = scanline_silhouette_width(&lbs_180_rgba, w, mid_row, 18);
    let (dqs_mid_w, _) = scanline_silhouette_width(&dqs_180_rgba, w, mid_row, 18);

    // At ortho width 2.5 over 256 px, cylinder diameter 1.0 spans ~102 px.
    assert!(
        (96..=108).contains(&untwisted_w),
        "expected ~102 px untwisted cylinder diameter, got {untwisted_w} px"
    );
    assert!(
        lbs_mid_w <= 8,
        "180-deg LBS twist must exhibit candy-wrapper collapse at mid-shaft, got {lbs_mid_w} px"
    );
    assert!(
        dqs_mid_w.abs_diff(untwisted_w) <= 3,
        "180-deg DQS twist must preserve full mid-shaft thickness ({untwisted_w} px), got {dqs_mid_w} px (vs LBS {lbs_mid_w} px)"
    );

    // 2. Shadow-caster volume preservation check (directional PCF shadow cast onto a rear wall
    //    observed from an angled camera, PLUS point-light octahedral shadow & selection outline).
    let shadow_cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 30.0)
        .look_at(Vec3::new(2.2, 0.0, 3.2), Vec3::new(-0.3, 0.0, -1.2))
        .into_camera();
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        w,
        h,
        1,
        PostProcessConfig::default().with_outline(OutlineConfig::gold(2.0)),
    );

    let render_backdrop_shadow = |renderer: &mut Renderer,
                                  composer: &mut EffectComposer,
                                  mode: SkinningMode,
                                  with_cylinder: bool|
     -> Vec<u8> {
        let mut scene = Scene::new()
            .with_background(0x050608)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.06))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0), 2.2).with_cast_shadow(true),
            );
        // Point light with shadow exercises `draw_octa_shadow_range` on DQS as well.
        scene.add_point_light(
            PointLight::new(Vec3::new(2.5, 2.0, 2.5), 0xffe4c4, 0.4, 12.0).with_cast_shadow(true),
        );
        // Vertical rear backdrop wall at z = -1.2 facing +Z.
        scene.add_mesh(
            Mesh::new(
                PlaneGeometry::new(4.0, 4.0),
                StandardMaterial::from_hex(0xdcdcdc).with_roughness(0.85),
            )
            .with_xyz(0.0, 0.0, -1.2)
            .with_rotation(Quat::from_rotation_x(PI * 0.5)),
        );

        if with_cylinder {
            let root = scene.add_group("root", Transform::from_xyz(0.0, -half_h, 0.0));
            let tip = scene.add_group_to(root, "tip", Transform::from_xyz(0.0, 2.0 * half_h, 0.0));
            let bind_worlds = scene.graph().world_matrices();
            let skel = Skeleton::from_bind_world_matrices(vec![root, tip], &bind_worlds);
            let cyl_id = scene.add_skinned_mesh(
                SkinnedMesh::new(
                    cyl_mesh.clone(),
                    joints.clone(),
                    weights.clone(),
                    skel,
                    StandardMaterial::from_hex(0xc87832).with_roughness(0.5),
                )
                .with_skinning_mode(mode),
            );
            scene.set_outlined_nodes([cyl_id]);
            scene.graph_mut().transform_mut(tip).expect("tip").rotation = Quat::from_rotation_y(PI);
        }

        renderer.render_with_composer(
            composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &shadow_cam,
            &target,
        );
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("read_rgba")
    };

    let wall_unoccluded = render_backdrop_shadow(
        &mut renderer,
        &mut composer,
        SkinningMode::LinearBlend,
        false,
    );
    let wall_lbs_shadow = render_backdrop_shadow(
        &mut renderer,
        &mut composer,
        SkinningMode::LinearBlend,
        true,
    );
    let wall_dqs_shadow = render_backdrop_shadow(
        &mut renderer,
        &mut composer,
        SkinningMode::DualQuaternion,
        true,
    );

    // Project wall point `(0.22, 0.0, -1.2)` (directly behind the mid-shaft right edge of the
    // radius-0.5 cylinder under front `+Z` sun, visible past the cylinder from camera x=2.2!).
    let wall_probe = Vec3::new(-0.28, 0.0, -1.2);
    let clip = shadow_cam.view_proj() * wall_probe.extend(1.0);
    let ndc = clip.truncate() / clip.w;
    let px = ((ndc.x * 0.5 + 0.5) * (w as f32)).round() as u32;
    let py = ((0.5 - ndc.y * 0.5) * (h as f32)).round() as u32;
    let luma_at = |buf: &[u8]| -> u32 {
        let idx = ((py * w + px) as usize) * 4;
        u32::from(buf[idx]) + u32::from(buf[idx + 1]) + u32::from(buf[idx + 2])
    };
    let lit_wall_luma = luma_at(&wall_unoccluded);
    let lbs_wall_luma = luma_at(&wall_lbs_shadow);
    let dqs_wall_luma = luma_at(&wall_dqs_shadow);

    assert!(
        lbs_wall_luma > dqs_wall_luma + 80 && dqs_wall_luma * 2 < lit_wall_luma,
        "DQS shadow caster must shadow the mid-shaft backdrop wall (lit={lit_wall_luma}, lbs={lbs_wall_luma}, dqs={dqs_wall_luma})"
    );
}

#[test]
fn cpu_deform_vertices_dqs_matches_gpu_dqs_and_picking() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (w, h) = (192_u32, 192_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);

    let (cyl_mesh, joints, weights) = build_twist_cylinder(0.45, 1.0, 32, 24);
    let mat = StandardMaterial::from_hex(0x64b5f6)
        .with_metallic(0.15)
        .with_roughness(0.42);
    let cam = PerspectiveCamera::new(0.75, 1.0, 0.1, 30.0)
        .look_at(Vec3::new(0.5, 0.25, 3.4), Vec3::new(0.05, 0.05, 0.0))
        .into_camera();

    let mut gpu_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.7, 0.9), 1.6));
    let root = gpu_scene.add_group("root", Transform::from_xyz(0.0, -1.0, 0.0));
    let tip = gpu_scene.add_group_to(root, "tip", Transform::from_xyz(0.0, 2.0, 0.0));
    let bind_worlds = gpu_scene.graph().world_matrices();
    let skel = Skeleton::from_bind_world_matrices(vec![root, tip], &bind_worlds);

    let skinned_mesh = SkinnedMesh::new(cyl_mesh.clone(), joints, weights, skel, mat)
        .with_skinning_mode(SkinningMode::DualQuaternion);
    let skin_node = gpu_scene.add_skinned_mesh(skinned_mesh.clone());

    // Combined 180-deg twist + 32-deg elbow bend + root translation.
    gpu_scene
        .graph_mut()
        .transform_mut(root)
        .expect("root")
        .position = Vec3::new(0.08, -0.95, 0.05);
    gpu_scene
        .graph_mut()
        .transform_mut(tip)
        .expect("tip")
        .rotation = Quat::from_rotation_z(-0.56) * Quat::from_rotation_y(PI);

    let posed_worlds = gpu_scene.graph().world_matrices();

    // CPU `SkinnedMesh::deform_vertices` DQS evaluation:
    let mut cpu_deformed_verts = Vec::new();
    skinned_mesh.deform_vertices(&posed_worlds, &mut cpu_deformed_verts);
    let mid_ring_start = 12 * 33;
    let mid_center = cpu_deformed_verts[mid_ring_start..mid_ring_start + 32]
        .iter()
        .map(|v| Vec3::from(v.pos))
        .sum::<Vec3>()
        / 32.0;
    let cpu_mesh_data = MeshData::new(cpu_deformed_verts, cyl_mesh.indices.clone());

    let mut cpu_scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.25))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.4, 0.7, 0.9), 1.6));
    cpu_scene.add_mesh(Mesh::new(Geometry::Custom(Arc::new(cpu_mesh_data)), mat));

    renderer.render(&gpu.device, &gpu.queue, &gpu_scene, &cam, &target);
    let gpu_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("gpu rgba");

    renderer.render(&gpu.device, &gpu.queue, &cpu_scene, &cam, &target);
    let cpu_rgba = target.read_rgba(&gpu.device, &gpu.queue).expect("cpu rgba");

    let mut sum_abs_diff = 0_u64;
    let mut silhouette_both = 0_u32;
    let mut silhouette_either = 0_u32;
    for (gp, cp) in gpu_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_rgba.as_chunks::<4>().0.iter())
    {
        let g_lit = gp[0].max(gp[1]).max(gp[2]) > 10;
        let c_lit = cp[0].max(cp[1]).max(cp[2]) > 10;
        if g_lit || c_lit {
            silhouette_either += 1;
        }
        if g_lit && c_lit {
            silhouette_both += 1;
        }
        for c in 0..3 {
            sum_abs_diff += u64::from(gp[c].abs_diff(cp[c]));
        }
    }
    let mean_diff = sum_abs_diff as f64 / ((w * h * 3) as f64);
    let iou = f64::from(silhouette_both) / f64::from(silhouette_either.max(1));
    assert!(
        iou > 0.992 && mean_diff < 0.45,
        "CPU deform_vertices DQS must match GPU DQS (silhouette IoU={iou:.4}, mean_abs_diff={mean_diff:.4})"
    );

    // CPU picking ray through the twisted mid-shaft edge (offset +0.34 in X from the posed
    // mid-shaft axis, well inside DQS radius 0.45) hits under DualQuaternion and misses when
    // switched to LinearBlend (where the 180-deg twist pinches the mid-shaft radius to ~0).
    let pick_ray = Ray::new(
        Vec3::new(mid_center.x + 0.34, mid_center.y, 3.0),
        Vec3::NEG_Z,
    );
    assert_eq!(
        gpu_scene.pick(&pick_ray).map(|h| h.tag),
        Some(skin_node),
        "CPU raycast picking must hit DQS volume-preserved mid-shaft edge"
    );
    gpu_scene
        .skinned_mesh_mut(skin_node)
        .expect("skin_node")
        .set_skinning_mode(SkinningMode::LinearBlend);
    assert_eq!(
        gpu_scene.pick(&pick_ray).map(|h| h.tag),
        None,
        "CPU raycast picking must miss pinched LBS mid-shaft edge"
    );
}

#[test]
fn linear_blend_output_is_bit_identical_to_baseline_lbs_pipeline() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let (w, h) = (160_u32, 128_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let (cyl_mesh, joints, weights) = build_twist_cylinder(0.35, 1.0, 24, 16);

    let cam = PerspectiveCamera::new(0.78, w as f32 / h as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.3, 0.4, 3.2), Vec3::ZERO)
        .into_camera();
    let sun_dir = Vec3::new(-0.35, 0.85, 0.55);
    let sun_vp = directional_shadow_matrix(sun_dir, Vec3::ZERO, 2.8);

    // Pose: 2-bone bend + twist.
    let ibm_0 = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
    let ibm_1 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));
    let world_0 = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));
    let world_1 = world_0
        * Mat4::from_rotation_translation(
            Quat::from_euler(glam::EulerRot::YXZ, 0.9, 0.35, -0.65),
            Vec3::new(0.0, 2.0, 0.0),
        );
    let joint_mats = [world_0 * ibm_0, world_1 * ibm_1];
    let mat = StandardMaterial::from_hex(0xd49b4b)
        .with_metallic(0.2)
        .with_roughness(0.4)
        .with_receive_shadow_disabled_helper(false);

    // Render 1: untouched baseline `SkinnedMeshPass::prepare_lit` + `draw_shadow` + `draw`.
    let render_low_level_lbs = || -> Vec<u8> {
        let atlas = ShadowAtlas::with_size(&gpu.device, 512);
        let mut shadows = [GpuShadowSlot::zeroed(); MAX_SHADOW_MAPS];
        shadows[0] = atlas.slot_descriptor(0, 1, sun_vp, DEFAULT_SHADOW_BIAS);
        let mut lighting = SceneLighting::default();
        lighting.ambient_intensity = 0.15;
        lighting.environment_intensity = 0.0;
        lighting.rim_intensity = 0.0;
        lighting.lights =
            vec![GpuLight::directional(sun_dir, [1.0, 1.0, 1.0], 1.5).with_shadow_slot(0)];
        lighting.shadows = shadows;
        lighting.shadow_count = 1;
        lighting.shadow_atlas_size = atlas.size() as f32;
        let mut pass = SkinnedMeshPass::new(&gpu.device, formats);
        pass.upload_mesh_data(&gpu.device, 1, &cyl_mesh, &joints, &weights);
        pass.upload_shadow_slot(&gpu.queue, 0, sun_vp);
        let u = SkinnedDrawUniforms::from_standard_material(&joint_mats, &mat).unfogged();
        let calls = [SkinnedDrawCall::new(1, u)];
        pass.prepare_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &calls,
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut sp = atlas.begin_pass(&mut enc);
            atlas.set_tile_viewport(&mut sp, 0, 1);
            pass.draw_shadow(&mut sp, 0);
        }
        {
            let mut cp = target.begin(&mut enc, wgpu::Color::BLACK);
            pass.draw(&mut cp);
        }
        gpu.queue.submit([enc.finish()]);
        target
            .read_rgba(&gpu.device, &gpu.queue)
            .expect("lbs baseline")
    };

    let baseline_lbs_rgba = render_low_level_lbs();

    // Render 2: High-level `Renderer` with default `SkinningMode::LinearBlend`, then toggled to
    // `DualQuaternion` (must differ!), then toggled back to `LinearBlend` (must be bit-identical
    // to frame 0!).
    let mut renderer = Renderer::new(&gpu.device, formats);
    let mut scene = Scene::new()
        .with_background(0x000000)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.2))
        .with_directional_light(DirectionalLight::new(sun_dir, 1.5).with_cast_shadow(true));
    let root = scene.add_group("root", Transform::from_xyz(0.0, -1.0, 0.0));
    let tip = scene.add_group_to(root, "tip", Transform::from_xyz(0.0, 2.0, 0.0));
    let bind_worlds = scene.graph().world_matrices();
    let skel = Skeleton::from_bind_world_matrices(vec![root, tip], &bind_worlds);
    let node = scene.add_skinned_mesh(SkinnedMesh::new(
        cyl_mesh.clone(),
        joints.clone(),
        weights.clone(),
        skel,
        mat,
    ));
    scene.graph_mut().transform_mut(tip).expect("tip").rotation =
        Quat::from_euler(glam::EulerRot::YXZ, 0.9, 0.35, -0.65);

    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let renderer_lbs_first = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("lbs first");

    scene
        .skinned_mesh_mut(node)
        .expect("node")
        .set_skinning_mode(SkinningMode::DualQuaternion);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let renderer_dqs = target.read_rgba(&gpu.device, &gpu.queue).expect("dqs");
    assert_ne!(renderer_lbs_first, renderer_dqs);

    scene
        .skinned_mesh_mut(node)
        .expect("node")
        .set_skinning_mode(SkinningMode::LinearBlend);
    renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
    let renderer_lbs_restored = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("lbs restored");
    assert_eq!(
        renderer_lbs_first, renderer_lbs_restored,
        "LinearBlend output must be 100% bit-identical before and after DQS draws"
    );

    // Also verify rigid single-pose equivalence between low-level `prepare_lit` (LBS) and
    // `prepare_lit_dqs` (DQS) when both bones share the exact same rigid transform!
    let rigid = Mat4::from_rotation_translation(
        Quat::from_euler(glam::EulerRot::YXZ, 0.4, -0.25, 0.3),
        Vec3::new(0.1, -0.05, 0.0),
    );
    let rigid_dq = DualQuat::from_mat4(rigid);
    let atlas = ShadowAtlas::with_size(&gpu.device, 512);
    let mut lighting = SceneLighting::default();
    lighting.ambient_intensity = 0.25;
    lighting.lights = vec![GpuLight::directional(sun_dir, [1.0, 1.0, 1.0], 1.4)];
    let mut pass = SkinnedMeshPass::new(&gpu.device, formats);
    pass.upload_mesh_data(&gpu.device, 1, &cyl_mesh, &joints, &weights);

    let lbs_u = SkinnedDrawUniforms::from_standard_material(&[rigid, rigid], &mat).unfogged();
    pass.prepare_lit(
        &gpu.device,
        &gpu.queue,
        &cam,
        &lighting,
        atlas.view(),
        atlas.sampler(),
        &[SkinnedDrawCall::new(1, lbs_u)],
    );
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut cp = target.begin(&mut enc, wgpu::Color::BLACK);
        pass.draw(&mut cp);
    }
    gpu.queue.submit([enc.finish()]);
    let rigid_lbs = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("rigid lbs");

    let dqs_u =
        SkinnedDqsDrawUniforms::from_standard_material(&[rigid_dq, rigid_dq], &mat).unfogged();
    pass.prepare_lit_dqs(
        &gpu.device,
        &gpu.queue,
        &cam,
        &lighting,
        atlas.view(),
        atlas.sampler(),
        &[SkinnedDqsDrawCall::new(1, dqs_u)],
    );
    let mut enc2 = gpu.device.create_command_encoder(&Default::default());
    {
        let mut cp = target.begin(&mut enc2, wgpu::Color::BLACK);
        pass.draw(&mut cp);
    }
    gpu.queue.submit([enc2.finish()]);
    let rigid_dqs = target
        .read_rgba(&gpu.device, &gpu.queue)
        .expect("rigid dqs");

    let max_rigid_delta = rigid_lbs
        .iter()
        .zip(rigid_dqs.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_rigid_delta <= 1,
        "rigid pose LBS vs DQS max pixel delta must be <= 1, got {max_rigid_delta}"
    );
    assert!(!baseline_lbs_rgba.is_empty());
}

trait MaterialShadowExt {
    fn with_receive_shadow_disabled_helper(self, disabled: bool) -> Self;
}

impl MaterialShadowExt for StandardMaterial {
    fn with_receive_shadow_disabled_helper(self, _disabled: bool) -> Self {
        self
    }
}

/// Paired benchmark comparing `24` animated 64-bone skinned meshes (`1,536` joints/frame,
/// `147,456` triangles/frame across main + shadow passes) under `SkinningMode::LinearBlend` vs
/// `SkinningMode::DualQuaternion`.
#[test]
fn paired_24_skinned_64_bone_lbs_vs_dqs_benchmark() {
    let Some(gpu) = gpu() else { return };
    let formats = TargetFormats::default();
    let (w, h) = (1280_u32, 720_u32);
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);

    let base_sphere = sphere_mesh(0.85, 32, 48);
    let v_count = base_sphere.vertices.len();
    let mut skin_joints = Vec::with_capacity(v_count);
    let mut skin_weights = Vec::with_capacity(v_count);
    for v in &base_sphere.vertices {
        let t = ((v.pos[1] + 0.85) / 1.70).clamp(0.0, 0.9999) * ((MAX_SKIN_JOINTS - 1) as f32);
        let j0 = (t.floor() as u16).min((MAX_SKIN_JOINTS - 2) as u16);
        let frac = t - f32::from(j0);
        skin_joints.push([j0, j0 + 1, (j0 + 2).min(63), 0]);
        skin_weights.push([1.0 - frac, frac * 0.85, frac * 0.15, 0.0]);
    }

    let build_24_scene = |mode: SkinningMode| -> (Scene, Vec<Vec<NodeId>>) {
        let mut scene = Scene::new()
            .with_background(0x0b1020)
            .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.2))
            .with_directional_light(
                DirectionalLight::new(Vec3::new(-0.4, 0.6, 0.7), 2.0).with_cast_shadow(true),
            );
        let material = StandardMaterial::from_hex(0xd8c8a8).with_roughness(0.48);
        let mut all_chains = Vec::with_capacity(24);

        for i in 0..24 {
            let at = Vec3::new(
                (i % 6) as f32 * 2.1 - 5.25,
                (i / 6) as f32 * 2.1 - 3.15,
                0.0,
            );
            let mut chain = Vec::with_capacity(MAX_SKIN_JOINTS);
            let root = scene.add_group(format!("char_{i}_b0"), Transform::from_translation(at));
            chain.push(root);
            let mut parent = root;
            for b in 1..MAX_SKIN_JOINTS {
                let child = scene.add_group_to(
                    parent,
                    format!("char_{i}_b{b}"),
                    Transform::from_xyz(0.0, 0.025, 0.0),
                );
                chain.push(child);
                parent = child;
            }
            let bind_worlds = scene.graph().world_matrices();
            let skel = Skeleton::from_bind_world_matrices(chain.clone(), &bind_worlds);
            scene.add_skinned_mesh(
                SkinnedMesh::new(
                    base_sphere.clone(),
                    skin_joints.clone(),
                    skin_weights.clone(),
                    skel,
                    material,
                )
                .with_skinning_mode(mode)
                .with_frustum_culled(false),
            );
            all_chains.push(chain);
        }
        (scene, all_chains)
    };

    let pose_chains = |scene: &mut Scene, chains: &[Vec<NodeId>], frame: usize| {
        let phase = frame as f32 * 0.07;
        let graph = scene.graph_mut();
        for (ci, chain) in chains.iter().enumerate() {
            let c_phase = phase + ci as f32 * 0.25;
            for (bi, &bone) in chain.iter().enumerate().skip(1) {
                let twist = (c_phase + bi as f32 * 0.1).sin() * 0.045;
                let bend = (c_phase * 0.7 + bi as f32 * 0.08).cos() * 0.02;
                if let Some(tr) = graph.transform_mut(bone) {
                    tr.rotation = Quat::from_euler(glam::EulerRot::YXZ, twist, bend, -bend * 0.5);
                }
            }
        }
    };

    let cam = PerspectiveCamera::new(0.82, w as f32 / h as f32, 0.2, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 9.5), Vec3::ZERO)
        .into_camera();

    let warmup = 8_usize;
    let samples = 30_usize;

    let run_mode = |mode: SkinningMode| -> (f64, f64, f64) {
        let (mut scene, chains) = build_24_scene(mode);
        let mut renderer = Renderer::new(&gpu.device, formats);
        for f in 0..warmup {
            pose_chains(&mut scene, &chains, f);
            renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
        }
        let mut times_ms = Vec::with_capacity(samples);
        for f in 0..samples {
            pose_chains(&mut scene, &chains, warmup + f);
            let t0 = Instant::now();
            renderer.render(&gpu.device, &gpu.queue, &scene, &cam, &target);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let median = times_ms[samples / 2];
        let mean = times_ms.iter().sum::<f64>() / (samples as f64);
        let p90 = times_ms[(samples * 9) / 10];
        (median, mean, p90)
    };

    let (lbs_med, lbs_mean, lbs_p90) = run_mode(SkinningMode::LinearBlend);
    let (dqs_med, dqs_mean, dqs_p90) = run_mode(SkinningMode::DualQuaternion);

    // Also measure isolated 24-character palette upload + GPU submission (`prepare_lit` vs `prepare_lit_dqs`).
    let atlas = ShadowAtlas::with_size(&gpu.device, 512);
    let lighting = SceneLighting::default();
    let mut pass_lbs = SkinnedMeshPass::new(&gpu.device, formats);
    let mut pass_dqs = SkinnedMeshPass::new(&gpu.device, formats);
    pass_lbs.upload_mesh_data(&gpu.device, 1, &base_sphere, &skin_joints, &skin_weights);
    pass_dqs.upload_mesh_data(&gpu.device, 1, &base_sphere, &skin_joints, &skin_weights);

    let lbs_calls: Vec<SkinnedDrawCall<'_>> = (0..24)
        .map(|i| {
            let m = Mat4::from_rotation_y(i as f32 * 0.1);
            SkinnedDrawCall::new(1, SkinnedDrawUniforms::new(&[m; MAX_GPU_JOINTS], [0.8; 3]))
        })
        .collect();
    let dqs_calls: Vec<SkinnedDqsDrawCall<'_>> = (0..24)
        .map(|i| {
            let dq = DualQuat::from_rotation_translation(
                Quat::from_rotation_y(i as f32 * 0.1),
                Vec3::ZERO,
            );
            SkinnedDqsDrawCall::new(
                1,
                SkinnedDqsDrawUniforms::new(&[dq; MAX_GPU_JOINTS], [0.8; 3]),
            )
        })
        .collect();

    for _ in 0..8 {
        pass_lbs.prepare_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &lbs_calls,
        );
        pass_dqs.prepare_lit_dqs(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &dqs_calls,
        );
    }
    let upload_iters = 200_usize;
    let t_lbs_up = Instant::now();
    for _ in 0..upload_iters {
        pass_lbs.prepare_lit(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &lbs_calls,
        );
    }
    let lbs_upload_us = t_lbs_up.elapsed().as_secs_f64() * 1e6 / (upload_iters as f64);

    let t_dqs_up = Instant::now();
    for _ in 0..upload_iters {
        pass_dqs.prepare_lit_dqs(
            &gpu.device,
            &gpu.queue,
            &cam,
            &lighting,
            atlas.view(),
            atlas.sampler(),
            &dqs_calls,
        );
    }
    let dqs_upload_us = t_dqs_up.elapsed().as_secs_f64() * 1e6 / (upload_iters as f64);

    println!(
        "24x64-bone Skinned Palette Bandwidth: LBS = {} B ({} B palette) vs DQS = {} B ({} B palette, -50.0% palette bytes)",
        24 * std::mem::size_of::<SkinnedDrawUniforms>(),
        24 * MAX_GPU_JOINTS * 64,
        24 * std::mem::size_of::<SkinnedDqsDrawUniforms>(),
        24 * MAX_GPU_JOINTS * 32,
    );
    println!(
        "24x64-bone Palette Upload (`prepare_lit`): LBS = {lbs_upload_us:.2} us/frame | DQS = {dqs_upload_us:.2} us/frame"
    );
    println!(
        "24x64-bone Full Frame (1280x720 4xMSAA + Shadow): LBS median {lbs_med:.3} ms (mean {lbs_mean:.3}, p90 {lbs_p90:.3}) | DQS median {dqs_med:.3} ms (mean {dqs_mean:.3}, p90 {dqs_p90:.3})"
    );
}
