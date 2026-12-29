//! Metal / WebGPU integration & parity tests for Track 24A Nanite-lite meshlet DAG LOD,
//! normal-cone backface culling, frustum culling, two-phase Hi-Z occlusion culling, CPU downlevel
//! fallback, and [`ColorHook`] shading (`--features "meshlets compute"`).

#![cfg(feature = "meshlets")]

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use relic_core::glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, ColorHookValues, DirectionalLight, HemisphereLight, Mesh,
    MeshData, MeshletDag, MeshletMesh, Scene, StandardMaterial, Transform, build_meshlet_dag,
    sphere_mesh,
};
use relic_render::{ColorHook, GpuContext, OffscreenTarget, Renderer, TargetFormats};

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

/// Memoized closed sculpted 12,288-triangle sphere DAG so all tests share one QEM build.
fn sculpted_sphere_dag() -> Arc<MeshletDag> {
    static DAG: OnceLock<Arc<MeshletDag>> = OnceLock::new();
    Arc::clone(DAG.get_or_init(|| {
        let mut mesh: MeshData = sphere_mesh(1.4, 64, 96);
        // Add smooth multi-lobed sculptural relief while preserving welded positions at seams.
        for v in &mut mesh.vertices {
            let p = Vec3::from_array(v.pos);
            let dir = p.normalize_or_zero();
            let relief =
                1.0 + 0.08 * (6.0 * dir.x).sin() * (6.0 * dir.y).cos() + 0.05 * (9.0 * dir.z).cos();
            let sculpted = dir * (1.4 * relief);
            v.pos = sculpted.to_array();
            v.normal = dir.to_array();
        }
        Arc::new(build_meshlet_dag(&mesh))
    }))
}

fn lit_studio_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x0b0e14)
        .with_ambient_light(AmbientLight::new(0xdbe6ff, 0.25))
        .with_hemisphere_light(HemisphereLight::new(0xaecbff, 0x3b2f24, 0.45))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.55, 0.65, 0.52).normalize(), 2.6)
                .with_color_hex(0xfff0d6)
                .with_cast_shadow(true),
        );
    scene.studio_fill_intensity = 0.0;
    scene
}

fn is_non_bg(px: &[u8], bg_max: u8) -> bool {
    px[0] > bg_max || px[1] > bg_max || px[2] > bg_max
}

/// Asserts every pixel inside a central screen circle of `inner_radius_px` differs from the
/// corner background clear pixel `rgba[0..4]` (zero background pinhole cracks across mixed-LOD
/// cluster boundaries).
fn assert_watertight_inner_disc(
    rgba: &[u8],
    width: u32,
    height: u32,
    inner_radius_px: f32,
    label: &str,
) {
    let bg = &rgba[0..4];
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let r2 = inner_radius_px * inner_radius_px;
    let mut holes = 0_usize;
    let mut checked = 0_usize;
    let mut hole_bbox = [u32::MAX, u32::MAX, 0_u32, 0_u32];
    for y in 0..height {
        for x in 0..width {
            let dx = (x as f32 + 0.5) - cx;
            let dy = (y as f32 + 0.5) - cy;
            if dx * dx + dy * dy <= r2 {
                checked += 1;
                let off = ((y * width + x) * 4) as usize;
                let px = &rgba[off..off + 4];
                let matches_bg = px[0].abs_diff(bg[0]) <= 3
                    && px[1].abs_diff(bg[1]) <= 3
                    && px[2].abs_diff(bg[2]) <= 3;
                if matches_bg {
                    holes += 1;
                    hole_bbox[0] = hole_bbox[0].min(x);
                    hole_bbox[1] = hole_bbox[1].min(y);
                    hole_bbox[2] = hole_bbox[2].max(x);
                    hole_bbox[3] = hole_bbox[3].max(y);
                }
            }
        }
    }
    assert!(
        checked > 200,
        "{label}: inner disc checked too few pixels ({checked})"
    );
    assert_eq!(
        holes, 0,
        "{label}: detected {holes}/{checked} background crack/pinhole pixels (bg={bg:?}, bbox={hole_bbox:?}) inside sculpted sphere!"
    );
}

#[test]
fn meshlet_pbr_and_debug_cluster_render_and_continuous_lod_cut() {
    let Some(ctx) = gpu() else { return };
    let dag = sculpted_sphere_dag();
    assert!(
        dag.max_lod_level >= 2,
        "expected multi-level QEM DAG, got max_lod_level={}",
        dag.max_lod_level
    );

    let formats = TargetFormats::default();
    let mut renderer = Renderer::new(&ctx.device, formats);
    let target = OffscreenTarget::new(&ctx.device, 256, 256, formats);
    let cam_near = Camera::perspective(
        Vec3::new(0.0, 0.0, 4.4),
        Vec3::ZERO,
        Vec3::Y,
        0.72,
        1.0,
        0.2,
        100.0,
    );
    let cam_far = Camera::perspective(
        Vec3::new(0.0, 0.0, 22.0),
        Vec3::ZERO,
        Vec3::Y,
        0.72,
        1.0,
        0.2,
        100.0,
    );

    // Use a distinct royal-blue clear color so even the darkest shadow side of warm marble/bronze
    // never collides with the background clear color.
    let mut scene = lit_studio_scene().with_background(0x1234a8);
    let mat = StandardMaterial::dielectric_hex(0xe8c488, 0.36);
    let node = scene
        .add_meshlet_mesh(MeshletMesh::new(Arc::clone(&dag), mat).with_lod_error_threshold_px(0.6));

    // 1. Fine threshold render: verify PBR shading, zero cracks, backface cone culling, and
    // exact cluster accounting.
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam_near, &target);
    assert!(renderer.has_meshlet_pass());
    let fine_rgba = target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("read fine PBR frame");
    assert_watertight_inner_disc(&fine_rgba, 256, 256, 48.0, "PBR fine cut (0.6px)");

    let stats_fine = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("read fine meshlet stats");
    assert_eq!(stats_fine.total_clusters, dag.clusters.len() as u32);
    assert_eq!(
        stats_fine.total_clusters,
        stats_fine.drawn_clusters
            + stats_fine.culled_lod
            + stats_fine.culled_frustum
            + stats_fine.culled_cone
            + stats_fine.culled_hiz,
        "cluster counts must partition total_clusters: {stats_fine:?}"
    );
    assert!(stats_fine.drawn_clusters > 0);
    assert!(
        stats_fine.culled_cone > 0,
        "closed sphere must reject back-facing clusters via normal cones: {stats_fine:?}"
    );

    // 2. Intermediate & coarse LOD error thresholds: verify crack-free watertightness and
    // monotonic triangle reduction.
    scene
        .meshlet_mesh_mut(node)
        .expect("entry")
        .lod_error_threshold_px = 3.5;
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam_near, &target);
    let mid_rgba = target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("read mid PBR frame");
    assert_watertight_inner_disc(&mid_rgba, 256, 256, 46.0, "PBR mixed cut (3.5px)");
    let stats_mid = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("read mid meshlet stats");

    scene
        .meshlet_mesh_mut(node)
        .expect("entry")
        .lod_error_threshold_px = 14.0;
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam_near, &target);
    let coarse_rgba = target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("read coarse PBR frame");
    assert_watertight_inner_disc(&coarse_rgba, 256, 256, 44.0, "PBR coarse cut (14.0px)");
    let stats_coarse = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("read coarse meshlet stats");

    assert!(
        stats_fine.drawn_triangles > stats_mid.drawn_triangles
            && stats_mid.drawn_triangles >= stats_coarse.drawn_triangles
            && stats_fine.drawn_triangles > stats_coarse.drawn_triangles,
        "increasing LOD pixel threshold must reduce drawn triangles: fine={} mid={} coarse={}",
        stats_fine.drawn_triangles,
        stats_mid.drawn_triangles,
        stats_coarse.drawn_triangles
    );

    // Distance-based reduction at fixed 1.5 px threshold.
    scene
        .meshlet_mesh_mut(node)
        .expect("entry")
        .lod_error_threshold_px = 1.5;
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam_near, &target);
    let stats_near = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("near stats");
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam_far, &target);
    let stats_far = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("far stats");
    assert!(
        stats_near.drawn_triangles > stats_far.drawn_triangles,
        "distant camera must select coarser DAG cut: near={} far={}",
        stats_near.drawn_triangles,
        stats_far.drawn_triangles
    );

    println!(
        "[meshlet_lod] stats: fine={stats_fine:?} mid={stats_mid:?} coarse={stats_coarse:?} near={stats_near:?} far={stats_far:?}"
    );

    // 3. Debug cluster-color visualization mode: watertight and rich multi-hue cluster palette.
    scene
        .meshlet_mesh_mut(node)
        .expect("entry")
        .debug_cluster_colors = true;
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam_near, &target);
    let debug_rgba = target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("read debug cluster frame");
    assert_watertight_inner_disc(&debug_rgba, 256, 256, 46.0, "Debug cluster colors");

    let mut quantized_hues = HashSet::new();
    for y in 84..172_u32 {
        for x in 84..172_u32 {
            let off = ((y * 256 + x) * 4) as usize;
            let px = &debug_rgba[off..off + 4];
            if is_non_bg(px, 32) {
                quantized_hues.insert((px[0] / 32, px[1] / 32, px[2] / 32));
            }
        }
    }
    assert!(
        quantized_hues.len() >= 10,
        "debug_cluster_colors should display distinct cluster colors (got {} buckets)",
        quantized_hues.len()
    );
}

#[test]
fn meshlet_gpu_compute_vs_cpu_fallback_and_downlevel_parity() {
    let Some(ctx) = gpu() else { return };
    let dag = sculpted_sphere_dag();
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&ctx.device, 192, 192, formats);
    let cam = Camera::perspective(
        Vec3::new(0.0, 0.4, 5.2),
        Vec3::ZERO,
        Vec3::Y,
        0.72,
        1.0,
        0.2,
        100.0,
    );

    let mut scene = lit_studio_scene();
    // Centered sculpted monument (visible, mixed LOD + backface-cone culling).
    scene.add_meshlet_mesh(
        MeshletMesh::new(
            Arc::clone(&dag),
            StandardMaterial::dielectric_hex(0xe2d8c8, 0.36),
        )
        .with_transform(
            Transform::from_xyz(-0.5, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_y(0.45))
                .with_scale(Vec3::splat(0.95)),
        )
        .with_lod_error_threshold_px(2.0),
    );
    // Second visible monument.
    scene.add_meshlet_mesh(
        MeshletMesh::new(
            Arc::clone(&dag),
            StandardMaterial::metal_hex(0xc88d48, 0.30),
        )
        .with_transform(Transform::from_xyz(1.1, -0.2, -1.6).with_scale(Vec3::splat(0.8)))
        .with_lod_error_threshold_px(2.0),
    );
    // Partial/off-frustum monument straddling the far right frustum plane so per-cluster frustum
    // culling rejects off-screen clusters!
    scene.add_meshlet_mesh(
        MeshletMesh::new(
            Arc::clone(&dag),
            StandardMaterial::dielectric_hex(0x6da4d8, 0.40),
        )
        .with_transform(Transform::from_xyz(2.85, 0.0, -1.0))
        .with_lod_error_threshold_px(2.0),
    );

    // Frame-0 GPU compute culler render (no prior Hi-Z history, so predicates are 1:1 with CPU).
    let mut gpu_renderer = Renderer::new(&ctx.device, formats);
    gpu_renderer.set_gpu_culling(true);
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let gpu_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("gpu rgba");
    let gpu_stats = gpu_renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("gpu stats");
    assert!(
        gpu_stats.culled_frustum > 0,
        "straddling right-edge mesh must record per-cluster frustum culls: {gpu_stats:?}"
    );
    assert!(gpu_stats.culled_cone > 0);
    assert!(gpu_stats.culled_lod > 0);

    // CPU `select_dag_cut` fallback render on the same device.
    let mut cpu_renderer = Renderer::new(&ctx.device, formats);
    cpu_renderer.set_gpu_culling(false);
    cpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let cpu_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("cpu rgba");
    let cpu_stats = cpu_renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("cpu stats");

    // Cluster cut parity (allowing <= 2 boundary tie-break clusters from GPU vs CPU f32 FMA).
    assert!(
        gpu_stats.drawn_clusters.abs_diff(cpu_stats.drawn_clusters) <= 2,
        "GPU vs CPU drawn_clusters mismatch: gpu={gpu_stats:?} vs cpu={cpu_stats:?}"
    );

    // Pixel RMSE parity between GPU indirect culling and CPU DAG cut fallback.
    let mut sq_err_sum = 0.0_f64;
    let pixel_count = (192 * 192) as f64;
    for (pa, pb) in gpu_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_rgba.as_chunks::<4>().0)
    {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sq_err_sum += d * d;
        }
    }
    let rmse = (sq_err_sum / (pixel_count * 3.0)).sqrt();
    assert!(
        rmse < 2.5,
        "GPU indirect cluster render must match CPU DAG cut (RMSE = {rmse:.3})"
    );

    // Also verify strict WebGL2-style downlevel device (0 storage buffers, !supports_compute).
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    if let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        && let Ok((dl_device, dl_queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("meshlet-downlevel-webgl2"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
    {
        let mut dl_renderer = Renderer::new(&dl_device, formats);
        let dl_target = OffscreenTarget::new(&dl_device, 96, 96, formats);
        dl_renderer.render(&dl_device, &dl_queue, &scene, &cam, &dl_target);
        let dl_rgba = dl_target
            .read_rgba(&dl_device, &dl_queue)
            .expect("downlevel rgba");
        let lit_pixels = dl_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| is_non_bg(*px, 26))
            .count();
        assert!(
            lit_pixels > 400,
            "downlevel CPU-fallback device must render lit meshlet pixels (got {lit_pixels})"
        );
    }
}

#[cfg(feature = "compute")]
#[test]
fn meshlet_two_phase_hiz_occlusion_and_zero_lag_disocclusion() {
    let Some(ctx) = gpu() else { return };
    if !relic_render::supports_compute(&ctx.device) {
        return;
    }
    let dag = sculpted_sphere_dag();
    let formats = TargetFormats::default();
    let mut renderer = Renderer::new(&ctx.device, formats);
    assert!(renderer.gpu_culling());

    let target = OffscreenTarget::new(&ctx.device, 192, 192, formats);
    let cam = Camera::perspective(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(0.0, 0.0, -6.0),
        Vec3::Y,
        0.70,
        1.0,
        0.2,
        80.0,
    );

    let mut scene = lit_studio_scene();
    // Bright gold statue at z = -6.0.
    scene.add_meshlet_mesh(
        MeshletMesh::new(
            Arc::clone(&dag),
            StandardMaterial::metal_hex(0xffc94a, 0.22),
        )
        .with_transform(Transform::from_xyz(0.0, 0.0, -6.0))
        .with_lod_error_threshold_px(1.5),
    );
    // Dark matte stone occluder wall at z = -1.5 completely blocking the statue.
    let wall_node = scene.add(
        Mesh::new(
            BoxGeometry::new(7.5, 7.5, 0.4),
            StandardMaterial::dielectric_hex(0x222630, 0.92),
        )
        .with_xyz(0.0, 0.0, -1.5),
    );

    // Frame 0 + Frame 1 with wall present: Hi-Z pyramid built from the opaque depth pre-pass
    // must occlude every front-facing LOD-selected cluster of the hidden statue!
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let stats_f0 = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("f0 stats");
    assert!(
        stats_f0.culled_hiz > 0,
        "Frame-0 static wall Hi-Z must occlude hidden statue clusters: {stats_f0:?}"
    );
    assert_eq!(
        stats_f0.drawn_clusters, 0,
        "completely occluded statue should draw 0 clusters: {stats_f0:?}"
    );

    renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let stats_f1 = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("f1 stats");
    assert!(stats_f1.culled_hiz > 0);
    assert_eq!(stats_f1.drawn_clusters, 0);

    // Move the wall out of the way and render ONE frame: Two-Phase (Early + Late) Hi-Z culling
    // must disocclude the statue with ZERO 1-frame popping lag!
    if let Some(tf) = scene.graph_mut().transform_mut(wall_node) {
        *tf = Transform::from_xyz(30.0, 0.0, -1.5);
    }
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let stats_disoccluded = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("disoccluded stats");
    assert!(
        stats_disoccluded.drawn_clusters > 10,
        "Two-phase Late pass must immediately draw disoccluded clusters on frame 1: {stats_disoccluded:?}"
    );

    let rgba = target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("disoccluded rgba");
    let center_off = ((96 * 192 + 96) * 4) as usize;
    let center_px = &rgba[center_off..center_off + 4];
    assert!(
        center_px[0] > 80 && center_px[1] > 60,
        "disoccluded gold statue must appear immediately at viewport center (got {center_px:?})"
    );
}

#[test]
fn meshlet_color_hook_recolors_lit_and_debug_clusters() {
    let Some(ctx) = gpu() else { return };
    let dag = sculpted_sphere_dag();
    let formats = TargetFormats::default();

    const HOOK_WGSL: &str = "
        fn color_hook(rgb: vec3<f32>, _at: vec4<f32>) -> vec3<f32> {
            let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            return color_hook_data.values[0].rgb * (0.25 + lum);
        }
    ";
    let hook = ColorHook::new(HOOK_WGSL).expect("valid ColorHook");

    let mut renderer = Renderer::new(&ctx.device, formats);
    renderer.set_color_hook(Some(hook));

    let target = OffscreenTarget::new(&ctx.device, 128, 128, formats);
    let cam = Camera::perspective(
        Vec3::new(0.0, 0.0, 4.4),
        Vec3::ZERO,
        Vec3::Y,
        0.72,
        1.0,
        0.2,
        50.0,
    );

    let mut scene = lit_studio_scene();
    scene.set_color_hook_values(Some(ColorHookValues::new([[0.0, 0.95, 0.0, 1.0]])));
    let node = scene.add_meshlet_mesh(MeshletMesh::new(
        Arc::clone(&dag),
        StandardMaterial::dielectric_hex(0xd8cfc4, 0.4),
    ));

    renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let pbr_hook_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("pbr hook");
    let center = ((64 * 128 + 64) * 4) as usize;
    let px = &pbr_hook_rgba[center..center + 4];
    assert!(
        px[1] > 140 && px[1] > px[0].saturating_mul(2) && px[1] > px[2].saturating_mul(2),
        "ColorHook should tint PBR meshlet dominant green, got {px:?}"
    );

    scene
        .meshlet_mesh_mut(node)
        .expect("entry")
        .debug_cluster_colors = true;
    renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let dbg_hook_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("dbg hook");
    let dpx = &dbg_hook_rgba[center..center + 4];
    assert!(
        dpx[1] > 120 && dpx[1] > dpx[0].saturating_mul(2) && dpx[1] > dpx[2].saturating_mul(2),
        "ColorHook should also apply on debug_cluster_colors mode, got {dpx:?}"
    );
}

#[test]
fn instanced_meshlet_dag_renders_many_instances_with_per_instance_lod() {
    let Some(ctx) = gpu() else { return };
    let dag = sculpted_sphere_dag();
    let formats = TargetFormats::default();
    let mut renderer = Renderer::new(&ctx.device, formats);
    let target = OffscreenTarget::new(&ctx.device, 192, 192, formats);
    let cam = Camera::perspective(
        Vec3::new(0.0, 2.5, 8.0),
        Vec3::new(0.0, 0.0, -8.0),
        Vec3::Y,
        0.72,
        1.0,
        0.2,
        120.0,
    );

    // 64 instanced meshlet sculptures spanning near (z = 2) to far (z = -38), plus off-frustum.
    let mut instances = Vec::new();
    for iz in 0..8 {
        for ix in 0..8 {
            let x = (ix as f32 - 3.5) * 3.0;
            let z = 2.0 - (iz as f32) * 5.5;
            instances.push(
                relic_core::MeshletInstance::from_xyz(x, 0.0, z)
                    .with_uniform_scale(0.85)
                    .with_color_hex(if (ix + iz) % 2 == 0 {
                        0xd8b482
                    } else {
                        0x82b4d8
                    }),
            );
        }
    }

    let mut scene = lit_studio_scene();
    scene.add_meshlet_mesh(
        MeshletMesh::new(
            Arc::clone(&dag),
            StandardMaterial::dielectric_hex(0xffffff, 0.42),
        )
        .with_instances(instances)
        .with_lod_error_threshold_px(2.0),
    );

    renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
    let rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("rgba");
    let lit_pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| is_non_bg(*px, 26))
        .count();
    assert!(
        lit_pixels > 2_000,
        "instanced meshlet DAG batch must render visible lit pixels (got {lit_pixels})"
    );

    let stats = renderer
        .read_meshlet_stats(&ctx.device, &ctx.queue)
        .expect("instanced stats");
    assert_eq!(
        stats.total_clusters,
        (dag.clusters.len() as u32) * 64,
        "every instance-cluster pair must be evaluated: {stats:?}"
    );
    assert!(
        stats.drawn_clusters > 0 && stats.culled_lod > 0 && stats.culled_frustum > 0,
        "instanced meshlet culling must actively cull LOD + frustum while drawing visible clusters: {stats:?}"
    );
}

#[test]
fn meshlet_visibility_buffer_matches_forward_shading_single_and_instanced() {
    let ctx = match relic_render::GpuContext::headless_with(
        relic_render::GpuContextOptions::new().with_compute(true),
    ) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let dag = sculpted_sphere_dag();
    let cam = Camera::perspective(
        Vec3::new(0.0, 0.35, 5.0),
        Vec3::ZERO,
        Vec3::Y,
        0.72,
        1.0,
        0.2,
        100.0,
    );

    // Checkerboard albedo texture exercises analytical `db_dx/db_dy` + `textureSampleGrad`!
    let mut checker = vec![0_u8; 64 * 64 * 4];
    for y in 0..64_u32 {
        for x in 0..64_u32 {
            let white = ((x / 8) + (y / 8)) % 2 == 0;
            let off = ((y * 64 + x) * 4) as usize;
            let c = if white { 232_u8 } else { 70_u8 };
            checker[off] = c;
            checker[off + 1] = if white { 214 } else { 118 };
            checker[off + 2] = if white { 176 } else { 168 };
            checker[off + 3] = 255;
        }
    }
    let tex = relic_core::Texture2D::from_rgba8(64, 64, checker);

    for samples in [1_u32, 4_u32] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&ctx.device, 192, 192, formats);

        let mut scene = lit_studio_scene().with_background(0x142238);
        let tex_id = scene.add_texture(tex.clone());
        let textured_mat = StandardMaterial::dielectric_hex(0xffffff, 0.38)
            .with_albedo_map(tex_id)
            .with_uv_scale(3.0, 2.0);
        let n_single = scene.add_meshlet_mesh(
            MeshletMesh::new(Arc::clone(&dag), textured_mat)
                .with_xyz(-0.95, 0.0, 0.0)
                .with_uniform_scale(0.85)
                .with_lod_error_threshold_px(1.5),
        );
        let n_inst = scene.add_meshlet_mesh(
            MeshletMesh::new(
                Arc::clone(&dag),
                StandardMaterial::metal_hex(0xdca854, 0.28),
            )
            .with_instances([
                relic_core::MeshletInstance::from_xyz(1.0, 0.35, -0.8)
                    .with_uniform_scale(0.62)
                    .with_color_hex(0xffffff),
                relic_core::MeshletInstance::from_xyz(1.05, -0.55, -2.0)
                    .with_uniform_scale(0.58)
                    .with_color_hex(0x88c0f0),
            ])
            .with_lod_error_threshold_px(1.5),
        );

        let mut fwd_renderer = Renderer::new(&ctx.device, formats);
        fwd_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
        let fwd_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("fwd rgba");

        scene
            .meshlet_mesh_mut(n_single)
            .expect("single")
            .visibility_mode = relic_core::MeshletVisibilityMode::VisibilityBuffer;
        scene
            .meshlet_mesh_mut(n_inst)
            .expect("inst")
            .visibility_mode = relic_core::MeshletVisibilityMode::VisibilityBuffer;

        let mut vis_renderer = Renderer::new(&ctx.device, formats);
        vis_renderer.set_gpu_culling(true);
        assert!(
            vis_renderer.supports_meshlet_visibility_buffer(),
            "compute headless device must expose >= 5 storage buffers for visbuf"
        );
        vis_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
        vis_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &target);
        let vis_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("vis rgba");

        let mut sq_err = 0.0_f64;
        let mut lit_vis_px = 0_usize;
        for (pa, pb) in fwd_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(vis_rgba.as_chunks::<4>().0)
        {
            if pb[0].abs_diff(20) > 6 || pb[1].abs_diff(34) > 6 || pb[2].abs_diff(56) > 6 {
                lit_vis_px += 1;
            }
            for c in 0..3 {
                let d = f64::from(pa[c]) - f64::from(pb[c]);
                sq_err += d * d;
            }
        }
        let rmse = (sq_err / (192.0 * 192.0 * 3.0)).sqrt();
        println!("[meshlet_visbuf] samples={samples} lit_px={lit_vis_px} rmse={rmse:.3}");
        assert!(
            lit_vis_px > 4_000,
            "visbuf (samples={samples}) rendered too few meshlet pixels: {lit_vis_px}"
        );
        // Allow small silhouette AA delta at 4× MSAA (visbuf is 1× visibility ID); 1× should match tightly.
        let max_rmse = if samples == 1 { 6.0 } else { 14.0 };
        assert!(
            rmse < max_rmse,
            "visbuf (samples={samples}) diverged from forward shading: RMSE={rmse:.3} (limit {max_rmse})"
        );
    }

    // Exercise EffectComposer (HDR Rgba16Float) + 128 instanced meshlets (sum_emit > 4096 realloc path).
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&ctx.device, 320, 180, formats);
    let mut composer = relic_render::EffectComposer::with_config(
        &ctx.device,
        320,
        180,
        1,
        relic_render::PostProcessConfig::default(),
    );
    let mut scene = lit_studio_scene().with_background(0x142238);
    let mut insts = Vec::new();
    for iz in 0..16 {
        for ix in 0..8 {
            insts.push(
                relic_core::MeshletInstance::from_xyz(
                    (ix as f32 - 3.5) * 2.4,
                    0.0,
                    -2.0 - (iz as f32) * 3.0,
                )
                .with_uniform_scale(0.8)
                .with_color_hex(0xdca854),
            );
        }
    }
    scene.add_meshlet_mesh(
        MeshletMesh::new(
            Arc::clone(&dag),
            StandardMaterial::metal_hex(0xdca854, 0.28),
        )
        .with_instances(insts)
        .with_lod_error_threshold_px(1.5)
        .with_visibility_mode(relic_core::MeshletVisibilityMode::VisibilityBuffer),
    );
    let cam_hdr = Camera::perspective(
        Vec3::new(0.0, 4.0, 10.0),
        Vec3::new(0.0, 0.0, -10.0),
        Vec3::Y,
        0.68,
        320.0 / 180.0,
        0.35,
        240.0,
    );
    let mut hdr_renderer = Renderer::new(&ctx.device, formats);
    hdr_renderer.set_gpu_culling(true);
    hdr_renderer.render_with_composer(
        &mut composer,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam_hdr,
        &target,
    );
    let hdr_rgba = target.read_rgba(&ctx.device, &ctx.queue).expect("hdr rgba");
    let lit_hdr = hdr_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 90 && px[1] > 60)
        .count();
    println!("[meshlet_visbuf_hdr_128] lit_hdr={lit_hdr}");
    assert!(
        lit_hdr > 2_000,
        "HDR EffectComposer + 128 instanced visbuf rendered too few pixels: {lit_hdr}"
    );
}
