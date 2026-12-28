//! Retina-inspired temporal flicker, moving-object ghosting parity, built-in reactive mask smear
//! prevention, and still-scene `0.000 ms` overhead GPU tests for TAA and TAAU.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

#![forbid(unsafe_code)]

mod taa_support;

use relic_core::glam::{Mat4, Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, Camera, DirectionalLight, EnvironmentConfig, EnvironmentMap,
    InstancedMesh, Mesh, NodeId, Points, PointsMaterial, Scene, Skeleton, SkinnedMesh,
    SkinningMode, SphereGeometry, Sprite, StandardMaterial, Texture2D, TextureId, Transform, Water,
    WaterSurface, box_mesh,
};
use relic_render::{
    EffectComposer, GpuContext, GpuContextOptions, OffscreenTarget, PostProcessConfig, Renderer,
    TaaConfig, TargetFormats, supports_gpu_timings,
};
use taa_support::*;

const TEST_W: u32 = 256;
const TEST_H: u32 = 144;
const REF_SS: u32 = 4;

fn scaled_rig(gpu: &GpuContext, samples: u32, scale: f32) -> Rig<'_> {
    let mut rig = Rig::new(gpu, TEST_W, TEST_H, samples);
    rig.composer.set_render_scale(scale);
    rig
}

fn test_camera() -> Camera {
    relic_core::PerspectiveCamera::new(0.72, TEST_W as f32 / TEST_H as f32, 0.1, 30.0)
        .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO)
        .into_camera()
}

fn taa_cfg(upscale: bool) -> PostProcessConfig {
    bare().with_taa(TaaConfig::new().with_samples(8).with_upscaling(upscale))
}

#[inline]
fn px_rgb_sq_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db) / 3.0
}

fn mask_diff_from_backdrop(frame: &Frame, backdrop: &Frame, threshold: f32) -> Vec<bool> {
    frame
        .rgb
        .iter()
        .zip(&backdrop.rgb)
        .map(|(&a, &b)| px_rgb_sq_diff(a, b).sqrt() > threshold)
        .collect()
}

fn dilate_mask(mask: &[bool], w: u32, h: u32, radius: i32) -> Vec<bool> {
    let (wi, hi) = (w as i32, h as i32);
    let mut out = vec![false; mask.len()];
    for y in 0..hi {
        for x in 0..wi {
            let mut hit = false;
            'search: for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let sx = (x + dx).clamp(0, wi - 1) as u32;
                    let sy = (y + dy).clamp(0, hi - 1) as u32;
                    if mask[(sy * w + sx) as usize] {
                        hit = true;
                        break 'search;
                    }
                }
            }
            out[(y as u32 * w + x as u32) as usize] = hit;
        }
    }
    out
}

/// Aggregated ghosting and Retina-inspired temporal flicker metrics across a motion sequence.
#[derive(Clone, Copy, Debug)]
struct MotionMetrics {
    /// Trailing-edge disoccluded wake RMSE against supersampled ground truth.
    trailing_wake_rmse: f32,
    /// Moving-object interior + silhouette RMSE against supersampled ground truth.
    moving_object_rmse: f32,
    /// Frame-to-frame temporal residual flicker (`RMS((err_t - err_{t-1}))`) across active pixels.
    temporal_flicker_rmse: f32,
}

fn evaluate_motion_metrics(
    shown_frames: &[Frame],
    clean_wake_frames: &[Frame],
    ss_ref_frames: &[Frame],
    backdrop: &Frame,
) -> MotionMetrics {
    assert_eq!(shown_frames.len(), clean_wake_frames.len());
    assert_eq!(shown_frames.len(), ss_ref_frames.len());
    let w = backdrop.width;
    let h = backdrop.rgb.len() as u32 / w;

    let mut wake_sq = 0.0_f64;
    let mut wake_n = 0_u64;
    let mut obj_sq = 0.0_f64;
    let mut obj_n = 0_u64;
    let mut flicker_sq = 0.0_f64;
    let mut flicker_n = 0_u64;

    let mut prev_obj_mask = mask_diff_from_backdrop(&ss_ref_frames[0], backdrop, 0.025);
    let mut prev_err_luma = vec![0.0_f32; backdrop.rgb.len()];
    for (i, slot) in prev_err_luma.iter_mut().enumerate() {
        let x = (i as u32) % w;
        let y = (i as u32) / w;
        *slot = shown_frames[0].luma(x, y) - ss_ref_frames[0].luma(x, y);
    }

    for t in 1..shown_frames.len() {
        let shown = &shown_frames[t];
        let clean_wake = &clean_wake_frames[t];
        let ss_ref = &ss_ref_frames[t];
        let curr_obj_mask = mask_diff_from_backdrop(ss_ref, backdrop, 0.025);
        let curr_guard = dilate_mask(&curr_obj_mask, w, h, 3);

        for i in 0..backdrop.rgb.len() {
            let x = (i as u32) % w;
            let y = (i as u32) / w;
            let in_wake = prev_obj_mask[i] && !curr_guard[i];
            let on_obj = curr_obj_mask[i];

            if in_wake {
                wake_sq += f64::from(px_rgb_sq_diff(shown.rgb[i], clean_wake.rgb[i]));
                wake_n += 1;
            }
            if on_obj {
                obj_sq += f64::from(px_rgb_sq_diff(shown.rgb[i], ss_ref.rgb[i]));
                obj_n += 1;
            }

            let ref_luma = if in_wake {
                clean_wake.luma(x, y)
            } else {
                ss_ref.luma(x, y)
            };
            let err_luma = shown.luma(x, y) - ref_luma;
            if in_wake || on_obj || prev_obj_mask[i] {
                let df = f64::from(err_luma - prev_err_luma[i]);
                flicker_sq += df * df;
                flicker_n += 1;
            }
            prev_err_luma[i] = err_luma;
        }
        prev_obj_mask = curr_obj_mask;
    }

    assert!(
        wake_n > 50,
        "expected non-trivial trailing wake pixels, got {wake_n}"
    );
    assert!(
        obj_n > 50,
        "expected non-trivial moving object pixels, got {obj_n}"
    );
    MotionMetrics {
        trailing_wake_rmse: (wake_sq / wake_n as f64).sqrt() as f32,
        moving_object_rmse: (obj_sq / obj_n as f64).sqrt() as f32,
        temporal_flicker_rmse: (flicker_sq / flicker_n.max(1) as f64).sqrt() as f32,
    }
}

/// Renders the exact ghost-free 1-frame reference for newly uncovered wake pixels at `jittered_cam`.
fn render_clean_wake_frame(
    gpu: &GpuContext,
    upscale: bool,
    config: PostProcessConfig,
    backdrop_scene: &Scene,
    curr_scene: &Scene,
    cam: &Camera,
    jittered_cam: &Camera,
) -> Frame {
    let (samples, scale) = if upscale { (1, 0.5) } else { (4, 1.0) };
    if !upscale {
        // Native 100% TAA outputs `color_tex` directly on newly disoccluded pixels (`1` sample at
        // `jittered_cam` with identical MSAA sample count).
        return Rig::new(gpu, TEST_W, TEST_H, samples).render(curr_scene, jittered_cam, bare());
    }
    // At 50% TAAU, advance a fresh upscaling composer to the exact Halton jitter phase of
    // `jittered_cam` using a zero-color additive reactive card so history weight stays near zero,
    // then render `curr_scene` once through the exact GPU `fs_taa_upscale` reconstruction kernel.
    let mut dummy = backdrop_scene.clone();
    let card = dummy.add_sprite(
        Sprite::new(Vec2::new(12.0, 12.0), [0.0, 0.0, 0.0, 1.0])
            .additive()
            .with_position(Vec3::new(0.0, 0.0, 0.5)),
    );
    let mut rig = scaled_rig(gpu, samples, scale);
    rig.composer.set_config(config);
    rig.composer.ensure_output_size(&gpu.device, TEST_W, TEST_H);
    let mut spins = 0_usize;
    while rig.composer.taa_jittered_camera(cam).jitter != jittered_cam.jitter {
        if let Some(t) = dummy.transform_mut(card) {
            t.position.x = (spins as f32) * 1e-3;
        }
        rig.render(&dummy, cam, config);
        spins += 1;
        assert!(spins < 128, "failed to match Halton jitter phase");
    }
    rig.render(curr_scene, cam, config)
}

/// Builds a patterned contrasting backdrop wall whose local 3×3 YCoCg variance spans dark-to-mid
/// contrast so variance clamping alone cannot hide a ghost wake without per-object motion vectors.
fn build_patterned_stage() -> (Scene, TextureId, TextureId) {
    let mut scene = Scene::new()
        .with_background(0x090d16)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.0, 0.0, 1.0), 0.0));

    // Contrasting background checkerboard (`12×12` tiles -> ~16 px tiles with sharp contrast edges
    // where local 3×3 YCoCg variance spans [0.01..0.46] linear RGB).
    let wall_tex = scene.add_texture(Texture2D::checkerboard(192, 12, 0x182232, 0x9ab0d0));
    let obj_tex = scene.add_texture(Texture2D::uv_grid(128, 8, 4, 0xfff066, 0xd9381e));

    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(5.6, 3.4, 0.08),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(1.0)
                .with_albedo_map(wall_tex),
        )
        .with_xyz(0.0, 0.0, -0.65),
    );
    (scene, wall_tex, obj_tex)
}

fn mover_pose(step: usize) -> (Vec3, Vec3, Quat) {
    // ~10.5 px/frame horizontal velocity at 256×144 across 12 frames.
    let x = -1.35 + step as f32 * 0.22;
    let box_pos = Vec3::new(x, 0.34, 0.15);
    let sphere_pos = Vec3::new(x - 0.12, -0.36, 0.15);
    let rot = Quat::from_rotation_z(0.18 + step as f32 * 0.06)
        * Quat::from_rotation_y(0.25 + step as f32 * 0.08);
    (box_pos, sphere_pos, rot)
}

fn add_box_and_sphere(scene: &mut Scene, obj_tex: TextureId, step: usize) -> (NodeId, NodeId) {
    let (box_pos, sphere_pos, rot) = mover_pose(step);
    let mat = StandardMaterial::from_hex(0xffffff)
        .with_roughness(1.0)
        .with_albedo_map(obj_tex);
    let box_id = scene.add_mesh(
        Mesh::new(BoxGeometry::new(0.62, 0.52, 0.42), mat)
            .with_position(box_pos)
            .with_rotation(rot),
    );
    let sphere_id = scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.30, 24), mat)
            .with_position(sphere_pos)
            .with_rotation(rot),
    );
    (box_id, sphere_id)
}

fn run_box_sphere_parity(gpu: &GpuContext, samples: u32, scale: f32, upscale: bool) {
    let cam = test_camera();
    let config = taa_cfg(upscale);
    let steps = 11_usize;

    let (backdrop_scene, _, _) = build_patterned_stage();
    let mut ss_rig = Rig::new(gpu, TEST_W * REF_SS, TEST_H * REF_SS, 1);
    let backdrop_ref = ss_rig
        .render(&backdrop_scene, &cam, bare())
        .downsample(REF_SS);

    let (mut vec_scene, _, vec_tex) = build_patterned_stage();
    let (box_node, sphere_node) = add_box_and_sphere(&mut vec_scene, vec_tex, 0);

    let (mut cam_scene, _, cam_tex) = build_patterned_stage();
    let (mut cam_box, mut cam_sphere) = add_box_and_sphere(&mut cam_scene, cam_tex, 0);

    let mut vec_rig = scaled_rig(gpu, samples, scale);
    let mut cam_rig = scaled_rig(gpu, samples, scale);

    // Settle initial pose identically in both rigs before launching fast motion.
    vec_rig.converge(&vec_scene, &cam, config);
    cam_rig.converge(&cam_scene, &cam, config);

    let mut ref_frames = Vec::with_capacity(steps);
    let mut clean_frames = Vec::with_capacity(steps);
    let mut vec_frames = Vec::with_capacity(steps);
    let mut cam_frames = Vec::with_capacity(steps);

    vec_rig.composer.set_config(config);
    let jcam0 = vec_rig.composer.taa_jittered_camera(&cam);
    ref_frames.push(ss_rig.render(&vec_scene, &cam, bare()).downsample(REF_SS));
    clean_frames.push(render_clean_wake_frame(
        gpu,
        upscale,
        config,
        &backdrop_scene,
        &vec_scene,
        &cam,
        &jcam0,
    ));
    vec_frames.push(vec_rig.render(&vec_scene, &cam, config));
    cam_frames.push(cam_rig.render(&cam_scene, &cam, config));

    for step in 1..steps {
        let (box_pos, sphere_pos, rot) = mover_pose(step);
        if let Some(t) = vec_scene.transform_mut(box_node) {
            t.position = box_pos;
            t.rotation = rot;
        }
        if let Some(t) = vec_scene.transform_mut(sphere_node) {
            t.position = sphere_pos;
            t.rotation = rot;
        }

        // Camera-only baseline: replace moving nodes each frame so TaaHistory runs the exact same
        // Moving clip & Halton jitter phase with zero per-object motion vectors.
        cam_scene.remove_node(cam_box);
        cam_scene.remove_node(cam_sphere);
        (cam_box, cam_sphere) = add_box_and_sphere(&mut cam_scene, cam_tex, step);

        let jcam = vec_rig.composer.taa_jittered_camera(&cam);
        ref_frames.push(ss_rig.render(&vec_scene, &cam, bare()).downsample(REF_SS));
        clean_frames.push(render_clean_wake_frame(
            gpu,
            upscale,
            config,
            &backdrop_scene,
            &vec_scene,
            &cam,
            &jcam,
        ));
        vec_frames.push(vec_rig.render(&vec_scene, &cam, config));
        cam_frames.push(cam_rig.render(&cam_scene, &cam, config));
        assert!(
            vec_rig.composer.taa_settling(),
            "step {step}: motion keeps TAA open"
        );
    }

    let m_vec = evaluate_motion_metrics(&vec_frames, &clean_frames, &ref_frames, &backdrop_ref);
    let m_cam = evaluate_motion_metrics(&cam_frames, &clean_frames, &ref_frames, &backdrop_ref);
    let wake_reduction =
        100.0 * (1.0 - m_vec.trailing_wake_rmse / m_cam.trailing_wake_rmse.max(1e-6));
    let obj_reduction =
        100.0 * (1.0 - m_vec.moving_object_rmse / m_cam.moving_object_rmse.max(1e-6));
    let flicker_reduction =
        100.0 * (1.0 - m_vec.temporal_flicker_rmse / m_cam.temporal_flicker_rmse.max(1e-6));

    let mode = if upscale {
        "50% TAAU"
    } else {
        "100% Native TAA"
    };
    eprintln!(
        "[{mode}] trailing-wake RMSE: motion-vec {:.5} vs camera-only {:.5} ({wake_reduction:.1}% reduction); \
         object RMSE: {:.5} vs {:.5} ({obj_reduction:.1}% reduction); \
         temporal flicker RMSE: {:.5} vs {:.5} ({flicker_reduction:.1}% reduction)",
        m_vec.trailing_wake_rmse,
        m_cam.trailing_wake_rmse,
        m_vec.moving_object_rmse,
        m_cam.moving_object_rmse,
        m_vec.temporal_flicker_rmse,
        m_cam.temporal_flicker_rmse,
    );

    assert!(
        m_cam.trailing_wake_rmse > 0.02,
        "[{mode}] camera-only baseline must exhibit trailing ghosting: {:.5}",
        m_cam.trailing_wake_rmse
    );
    assert!(
        m_vec.trailing_wake_rmse < 0.50 * m_cam.trailing_wake_rmse,
        "[{mode}] expected >50% trailing-edge ghosting reduction, got {:.5} vs {:.5} ({wake_reduction:.1}%)",
        m_vec.trailing_wake_rmse,
        m_cam.trailing_wake_rmse
    );
    assert!(
        m_vec.moving_object_rmse < m_cam.moving_object_rmse,
        "[{mode}] per-object motion vectors must sharpen moving textured geometry: {:.5} vs {:.5}",
        m_vec.moving_object_rmse,
        m_cam.moving_object_rmse
    );
    assert!(
        m_vec.temporal_flicker_rmse < m_cam.temporal_flicker_rmse,
        "[{mode}] per-object motion vectors must reduce Retina temporal flicker: {:.5} vs {:.5}",
        m_vec.temporal_flicker_rmse,
        m_cam.temporal_flicker_rmse
    );

    // Once motion stops, TAA converges cleanly and rests (`0%` idle GPU).
    let (settled, _) = vec_rig.converge(&vec_scene, &cam, config);
    assert!(!vec_rig.composer.taa_settling());
    let (fresh, _) = scaled_rig(gpu, samples, scale).converge(&vec_scene, &cam, config);
    assert!(
        settled.error(&fresh) < 0.0015,
        "[{mode}] settled error {:.5}",
        settled.error(&fresh)
    );
}

#[test]
fn fast_moving_textured_box_and_sphere_cut_ghosting_over_50_percent_under_native_taa() {
    let Some(gpu) = gpu() else { return };
    run_box_sphere_parity(&gpu, 4, 1.0, false);
}

#[test]
fn fast_moving_textured_box_and_sphere_cut_ghosting_over_50_percent_under_half_res_taau() {
    let Some(gpu) = gpu() else { return };
    run_box_sphere_parity(&gpu, 1, 0.5, true);
}

fn build_instanced_scatter(obj_tex: TextureId, step: usize) -> InstancedMesh {
    let mat = StandardMaterial::from_hex(0xffffff)
        .with_roughness(1.0)
        .with_albedo_map(obj_tex);
    let mut inst = InstancedMesh::new(BoxGeometry::new(0.46, 0.46, 0.36), mat, 8);
    // Instances 0..6 are static pillars along top/bottom borders; instances 6 & 7 streak across center.
    for i in 0..6 {
        let x = -1.5 + (i % 3) as f32 * 1.5;
        let y = if i < 3 { 0.92 } else { -0.92 };
        inst.set_matrix_at(i, Mat4::from_translation(Vec3::new(x, y, 0.1)));
    }
    let x = -1.30 + step as f32 * 0.22;
    let rot = Quat::from_rotation_z(0.12 + step as f32 * 0.07);
    inst.set_matrix_at(
        6,
        Mat4::from_rotation_translation(rot, Vec3::new(x, 0.26, 0.18)),
    );
    inst.set_matrix_at(
        7,
        Mat4::from_rotation_translation(rot, Vec3::new(x - 0.10, -0.26, 0.18)),
    );
    inst
}

#[test]
fn animated_instanced_mesh_emits_per_instance_motion_vectors_and_rests() {
    let Some(gpu) = gpu() else { return };
    let cam = test_camera();
    let config = taa_cfg(false);
    let steps = 11_usize;

    let (mut base_scene, _, base_tex) = build_patterned_stage();
    let mut static_only = build_instanced_scatter(base_tex, 0);
    static_only.set_matrix_at(6, Mat4::from_translation(Vec3::new(0.0, 99.0, 0.0)));
    static_only.set_matrix_at(7, Mat4::from_translation(Vec3::new(0.0, 99.0, 0.0)));
    base_scene.add_instanced_mesh(static_only);
    let mut ss_rig = Rig::new(&gpu, TEST_W * REF_SS, TEST_H * REF_SS, 1);
    let backdrop_ref = ss_rig.render(&base_scene, &cam, bare()).downsample(REF_SS);

    let (mut vec_scene, _, vec_tex) = build_patterned_stage();
    let inst_node = vec_scene.add_instanced_mesh(build_instanced_scatter(vec_tex, 0));

    let (mut cam_scene, _, cam_tex) = build_patterned_stage();
    let mut cam_inst = cam_scene.add_instanced_mesh(build_instanced_scatter(cam_tex, 0));

    let mut vec_rig = scaled_rig(&gpu, 4, 1.0);
    let mut cam_rig = scaled_rig(&gpu, 4, 1.0);
    vec_rig.converge(&vec_scene, &cam, config);
    cam_rig.converge(&cam_scene, &cam, config);

    let jcam0 = vec_rig.composer.taa_jittered_camera(&cam);
    let mut ref_frames = vec![ss_rig.render(&vec_scene, &cam, bare()).downsample(REF_SS)];
    let mut clean_frames = vec![render_clean_wake_frame(
        &gpu,
        false,
        config,
        &base_scene,
        &vec_scene,
        &cam,
        &jcam0,
    )];
    let mut vec_frames = vec![vec_rig.render(&vec_scene, &cam, config)];
    let mut cam_frames = vec![cam_rig.render(&cam_scene, &cam, config)];

    for step in 1..steps {
        let x = -1.30 + step as f32 * 0.22;
        let rot = Quat::from_rotation_z(0.12 + step as f32 * 0.07);
        if let Some(inst) = vec_scene.instanced_mesh_mut(inst_node) {
            inst.set_matrix_at(
                6,
                Mat4::from_rotation_translation(rot, Vec3::new(x, 0.26, 0.18)),
            );
            inst.set_matrix_at(
                7,
                Mat4::from_rotation_translation(rot, Vec3::new(x - 0.10, -0.26, 0.18)),
            );
        }

        cam_scene.remove_node(cam_inst);
        cam_inst = cam_scene.add_instanced_mesh(build_instanced_scatter(cam_tex, step));

        let jcam = vec_rig.composer.taa_jittered_camera(&cam);
        ref_frames.push(ss_rig.render(&vec_scene, &cam, bare()).downsample(REF_SS));
        clean_frames.push(render_clean_wake_frame(
            &gpu,
            false,
            config,
            &base_scene,
            &vec_scene,
            &cam,
            &jcam,
        ));
        vec_frames.push(vec_rig.render(&vec_scene, &cam, config));
        cam_frames.push(cam_rig.render(&cam_scene, &cam, config));
        assert!(vec_rig.composer.taa_settling());
    }

    let m_vec = evaluate_motion_metrics(&vec_frames, &clean_frames, &ref_frames, &backdrop_ref);
    let m_cam = evaluate_motion_metrics(&cam_frames, &clean_frames, &ref_frames, &backdrop_ref);
    let reduction = 100.0 * (1.0 - m_vec.trailing_wake_rmse / m_cam.trailing_wake_rmse.max(1e-6));
    eprintln!(
        "[InstancedMesh] trailing-wake RMSE: motion-vec {:.5} vs camera-only {:.5} ({reduction:.1}% reduction); \
         object RMSE: {:.5} vs {:.5}",
        m_vec.trailing_wake_rmse,
        m_cam.trailing_wake_rmse,
        m_vec.moving_object_rmse,
        m_cam.moving_object_rmse,
    );
    assert!(
        m_vec.trailing_wake_rmse < 0.50 * m_cam.trailing_wake_rmse,
        "expected >50% InstancedMesh trailing-wake reduction, got {:.5} vs {:.5}",
        m_vec.trailing_wake_rmse,
        m_cam.trailing_wake_rmse
    );
    assert!(m_vec.moving_object_rmse < m_cam.moving_object_rmse);

    vec_rig.converge(&vec_scene, &cam, config);
    assert!(!vec_rig.composer.taa_settling());
}

fn add_skinned_mover(
    scene: &mut Scene,
    obj_tex: TextureId,
    mode: SkinningMode,
    step: usize,
) -> (NodeId, NodeId, NodeId) {
    let root = scene.add_group("skin_root", Transform::default());
    let bone = scene.add_group_to(root, "skin_bone", Transform::default());
    let bind_worlds = scene.graph().world_matrices();
    let skeleton = Skeleton::from_bind_world_matrices(vec![root, bone], &bind_worlds);

    let data = box_mesh(Vec3::new(0.64, 0.78, 0.36));
    let vcount = data.vertices.len();
    let mat = StandardMaterial::from_hex(0xffffff)
        .with_roughness(1.0)
        .with_albedo_map(obj_tex);
    let skin_node = scene.add_skinned_mesh(
        SkinnedMesh::new(
            data,
            vec![[1, 0, 0, 0]; vcount],
            vec![[1.0, 0.0, 0.0, 0.0]; vcount],
            skeleton,
            mat,
        )
        .with_skinning_mode(mode)
        .with_frustum_culled(false),
    );
    if let Some(t) = scene.transform_mut(bone) {
        t.position = Vec3::new(-1.32 + step as f32 * 0.22, 0.0, 0.16);
        t.rotation = Quat::from_rotation_z(0.15 + step as f32 * 0.05);
    }
    (root, bone, skin_node)
}

#[test]
fn skeletal_skinned_mesh_lbs_and_dqs_emit_per_bone_motion_vectors_and_rest() {
    let Some(gpu) = gpu() else { return };
    let cam = test_camera();
    let config = taa_cfg(false);
    let steps = 11_usize;

    let (backdrop_scene, _, _) = build_patterned_stage();
    let mut ss_rig = Rig::new(&gpu, TEST_W * REF_SS, TEST_H * REF_SS, 1);
    let backdrop_ref = ss_rig
        .render(&backdrop_scene, &cam, bare())
        .downsample(REF_SS);

    for mode in [SkinningMode::LinearBlend, SkinningMode::DualQuaternion] {
        let (mut vec_scene, _, vec_tex) = build_patterned_stage();
        let (_, bone_node, _) = add_skinned_mover(&mut vec_scene, vec_tex, mode, 0);

        let (mut cam_scene, _, cam_tex) = build_patterned_stage();
        let (mut cam_root, _, mut cam_skin) = add_skinned_mover(&mut cam_scene, cam_tex, mode, 0);

        let mut vec_rig = scaled_rig(&gpu, 4, 1.0);
        let mut cam_rig = scaled_rig(&gpu, 4, 1.0);
        vec_rig.converge(&vec_scene, &cam, config);
        cam_rig.converge(&cam_scene, &cam, config);

        let jcam0 = vec_rig.composer.taa_jittered_camera(&cam);
        let mut ref_frames = vec![ss_rig.render(&vec_scene, &cam, bare()).downsample(REF_SS)];
        let mut clean_frames = vec![render_clean_wake_frame(
            &gpu,
            false,
            config,
            &backdrop_scene,
            &vec_scene,
            &cam,
            &jcam0,
        )];
        let mut vec_frames = vec![vec_rig.render(&vec_scene, &cam, config)];
        let mut cam_frames = vec![cam_rig.render(&cam_scene, &cam, config)];

        for step in 1..steps {
            if let Some(t) = vec_scene.transform_mut(bone_node) {
                t.position = Vec3::new(-1.32 + step as f32 * 0.22, 0.0, 0.16);
                t.rotation = Quat::from_rotation_z(0.15 + step as f32 * 0.05);
            }
            cam_scene.remove_node(cam_skin);
            cam_scene.remove_node(cam_root);
            (cam_root, _, cam_skin) = add_skinned_mover(&mut cam_scene, cam_tex, mode, step);

            let jcam = vec_rig.composer.taa_jittered_camera(&cam);
            ref_frames.push(ss_rig.render(&vec_scene, &cam, bare()).downsample(REF_SS));
            clean_frames.push(render_clean_wake_frame(
                &gpu,
                false,
                config,
                &backdrop_scene,
                &vec_scene,
                &cam,
                &jcam,
            ));
            vec_frames.push(vec_rig.render(&vec_scene, &cam, config));
            cam_frames.push(cam_rig.render(&cam_scene, &cam, config));
            assert!(vec_rig.composer.taa_settling());
        }

        let m_vec = evaluate_motion_metrics(&vec_frames, &clean_frames, &ref_frames, &backdrop_ref);
        let m_cam = evaluate_motion_metrics(&cam_frames, &clean_frames, &ref_frames, &backdrop_ref);
        let reduction =
            100.0 * (1.0 - m_vec.trailing_wake_rmse / m_cam.trailing_wake_rmse.max(1e-6));
        eprintln!(
            "[SkinnedMesh {mode:?}] trailing-wake RMSE: motion-vec {:.5} vs camera-only {:.5} ({reduction:.1}% reduction)",
            m_vec.trailing_wake_rmse, m_cam.trailing_wake_rmse
        );
        assert!(
            m_vec.trailing_wake_rmse < 0.50 * m_cam.trailing_wake_rmse,
            "[{mode:?}] expected >50% SkinnedMesh trailing-wake reduction, got {:.5} vs {:.5}",
            m_vec.trailing_wake_rmse,
            m_cam.trailing_wake_rmse
        );

        vec_rig.converge(&vec_scene, &cam, config);
        assert!(!vec_rig.composer.taa_settling());
    }
}

#[test]
fn builtin_reactive_mask_prevents_glass_water_and_particle_smear_then_rests() {
    let Some(gpu) = gpu() else { return };

    // 1. Refractive transmissive glass + alpha-blended particles (`Points` + `Sprite`) streaking
    // across a backdrop at both 100% Native TAA and 50% TAAU.
    for (upscale, scale) in [(false, 1.0_f32), (true, 0.5_f32)] {
        let mut scene = Scene::new()
            .with_background(0x161c28)
            .with_ambient_light(AmbientLight::new(0xffffff, 0.6))
            .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 0.6, 0.8), 1.6));
        scene.environment = Some(EnvironmentConfig::new(EnvironmentMap::studio_softbox(
            48, 24,
        )));
        let checker = scene.add_texture(Texture2D::checkerboard(64, 16, 0x222a38, 0x627490));
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(5.4, 3.2, 0.08),
                StandardMaterial::from_hex(0xffffff)
                    .with_roughness(0.9)
                    .with_albedo_map(checker),
            )
            .with_xyz(0.0, 0.0, -0.8),
        );

        let glass = scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(0.65, 0.85, 0.14),
                StandardMaterial::refractive_glass(0x9ce8ff, 1.52, 0.03),
            )
            .with_xyz(-1.2, 0.25, 0.2),
        );
        let sprite_tex = scene.add_texture(Texture2D::from_rgba8(
            2,
            2,
            vec![
                255, 220, 90, 220, 255, 220, 90, 220, 255, 220, 90, 220, 255, 220, 90, 220,
            ],
        ));
        let sprite = scene.add_sprite(
            Sprite::new(Vec2::new(0.34, 0.34), [1.0, 0.9, 0.4, 0.88])
                .with_texture(sprite_tex)
                .with_position(Vec3::new(-1.2, -0.35, 0.25)),
        );
        let pts = scene.add_points(Points::new(
            vec![Vec3::new(-1.05, -0.42, 0.28), Vec3::new(-1.25, -0.28, 0.28)],
            PointsMaterial::new([0.4, 1.0, 0.85], 0.14).with_opacity(0.9),
        ));

        let cam = test_camera();
        let config = taa_cfg(upscale);
        let mut rig = scaled_rig(&gpu, 1, scale);
        rig.converge(&scene, &cam, config);

        let mut worst_mean_vs_fresh = 0.0_f32;
        for step in 1..=10_u32 {
            let x = -1.2 + step as f32 * 0.24;
            if let Some(t) = scene.transform_mut(glass) {
                t.position.x = x;
            }
            if let Some(t) = scene.transform_mut(sprite) {
                t.position.x = x;
            }
            if let Some(t) = scene.transform_mut(pts) {
                t.position.x = x + 1.2;
            }
            let shown = rig.render(&scene, &cam, config);
            assert!(rig.composer.taa_settling());

            // Compare against a fresh composer at the matching jitter index (zero stale trail).
            let mut fresh_rig = scaled_rig(&gpu, 1, scale);
            let mut fresh = fresh_rig.render(&scene, &cam, config);
            for _ in 0..step {
                fresh = fresh_rig.render(&scene, &cam, config);
            }
            worst_mean_vs_fresh = worst_mean_vs_fresh.max(shown.error(&fresh));
        }

        let label = if upscale { "50% TAAU" } else { "100% TAA" };
        let limit = if upscale { 0.018 } else { 0.010 };
        eprintln!(
            "[Reactive Glass+Particles {label}] worst mean diff vs fresh: {worst_mean_vs_fresh:.5}"
        );
        assert!(
            worst_mean_vs_fresh < limit,
            "[{label}] reactive glass/particles smeared: {worst_mean_vs_fresh}"
        );

        let (settled, _) = rig.converge(&scene, &cam, config);
        assert!(!rig.composer.taa_settling());
        let (fresh_settled, _) = scaled_rig(&gpu, 1, scale).converge(&scene, &cam, config);
        assert!(settled.error(&fresh_settled) < 0.0015);
    }

    // 2. Animated `Water` surface under advancing `scene.time` + panning camera leaves no wave
    // smear and settles cleanly once motion stops.
    let mut water_scene = Scene::new()
        .with_background(0x101826)
        .with_ambient_light(AmbientLight::new(0xbad4ff, 0.35))
        .with_directional_light(DirectionalLight::new(Vec3::new(-0.35, 0.75, -0.55), 2.2));
    water_scene.environment = Some(EnvironmentConfig::new(EnvironmentMap::sunset_sky(
        48,
        24,
        Vec3::new(-0.35, 0.55, -0.75).normalize(),
    )));
    let floor_tex = water_scene.add_texture(Texture2D::checkerboard(64, 16, 0x203242, 0x6c8ca0));
    water_scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(14.0, 0.1, 14.0),
            StandardMaterial::from_hex(0xffffff)
                .with_roughness(0.9)
                .with_albedo_map(floor_tex),
        )
        .with_xyz(0.0, -0.45, 0.0),
    );
    water_scene.add_water(Water::new(14.0, 14.0).with_surface(WaterSurface::lake()));

    let config = taa_cfg(false);
    let mut water_rig = scaled_rig(&gpu, 1, 1.0);
    let mut bare_water_rig = scaled_rig(&gpu, 1, 1.0);
    let mut cam =
        relic_core::PerspectiveCamera::new(0.75, TEST_W as f32 / TEST_H as f32, 0.1, 40.0)
            .look_at(Vec3::new(-0.6, 1.35, 3.2), Vec3::new(-0.6, 0.0, 0.0))
            .into_camera();
    water_rig.converge(&water_scene, &cam, config);

    let mut worst_water_diff = 0.0_f32;
    for step in 1..=8_u32 {
        water_scene.time = step as f32 * 0.25;
        let x = -0.6 + step as f32 * 0.16;
        cam = relic_core::PerspectiveCamera::new(0.75, TEST_W as f32 / TEST_H as f32, 0.1, 40.0)
            .look_at(Vec3::new(x, 1.35, 3.2), Vec3::new(x, 0.0, 0.0))
            .into_camera();
        let jcam = water_rig.composer.taa_jittered_camera(&cam);
        let shown = water_rig.render(&water_scene, &cam, config);
        let fresh = bare_water_rig.render(&water_scene, &jcam, bare());
        worst_water_diff = worst_water_diff.max(shown.error(&fresh));
    }
    eprintln!("[Reactive Water] worst mean diff vs fresh during wave+pan: {worst_water_diff:.5}");
    assert!(
        worst_water_diff < 0.015,
        "reactive water smeared during motion: {worst_water_diff}"
    );

    let (water_rest, _) = water_rig.converge(&water_scene, &cam, config);
    assert!(!water_rig.composer.taa_settling());
    let (water_fresh, _) = scaled_rig(&gpu, 1, 1.0).converge(&water_scene, &cam, config);
    assert!(water_rest.error(&water_fresh) < 0.0015);
}

#[test]
fn still_scene_skips_velocity_and_builtin_reactive_passes_with_zero_gpu_overhead() {
    let gpu = match GpuContext::headless_with(GpuContextOptions::new().with_gpu_timings(true)) {
        Ok(gpu) => gpu,
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            return;
        }
    };
    if !supports_gpu_timings(&gpu.device) {
        eprintln!("skipping: adapter has no timestamp queries");
        return;
    }

    let (mut scene, _, tex) = build_patterned_stage();
    let (mover, _) = add_box_and_sphere(&mut scene, tex, 0);
    scene.add_instanced_mesh(build_instanced_scatter(tex, 0));
    add_skinned_mover(&mut scene, tex, SkinningMode::LinearBlend, 0);
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(0.5, 0.5, 0.1),
            StandardMaterial::refractive_glass(0xb8ecff, 1.5, 0.04),
        )
        .with_xyz(1.1, 0.4, 0.2),
    );
    scene.add_water(
        Water::new(2.4, 1.2)
            .with_surface(WaterSurface::lake())
            .with_position(Vec3::new(0.0, -1.1, 0.0)),
    );

    let cam = test_camera();
    let config = taa_cfg(false);
    let output = OffscreenTarget::new(
        &gpu.device,
        TEST_W,
        TEST_H,
        TargetFormats {
            samples: 1,
            ..TargetFormats::default()
        },
    );
    let mut composer = EffectComposer::with_config(&gpu.device, TEST_W, TEST_H, 4, config);
    let mut renderer = Renderer::new(&gpu.device, composer.hdr_formats());
    assert!(renderer.set_gpu_timings(&gpu.queue, true));

    // 1. During initial still-scene accumulation (`taa_settling() == true`), `taa resolve` runs
    // while both `motion vectors` and built-in `reactive mask` are skipped (0.000 ms).
    for _ in 0..5 {
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &output,
        );
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    assert!(composer.taa_settling());
    let accum_timings = renderer.gpu_timings().expect("accumulating GPU timings");
    let accum_names: Vec<&str> = accum_timings.passes().iter().map(|p| p.0).collect();
    eprintln!("[Still Accumulating Passes] {:?}", accum_timings.passes());
    assert!(accum_names.contains(&"taa resolve"));
    assert!(!accum_names.contains(&"motion vectors"));
    assert!(!accum_names.contains(&"reactive mask"));

    // 2. Once converged to rest (`!composer.taa_settling()`), TAA holds the converged history so
    // `motion vectors`, `reactive mask`, and `taa resolve` are all skipped (0.000 ms).
    let mut guard = 0_u32;
    while composer.taa_settling() {
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &output,
        );
        guard += 1;
        assert!(guard < 64, "still scene never settled");
    }
    for _ in 0..6 {
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &output,
        );
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    assert!(!composer.taa_settling());
    let still_timings = renderer.gpu_timings().expect("still-frame GPU timings");
    let still_names: Vec<&str> = still_timings.passes().iter().map(|p| p.0).collect();
    eprintln!("[Still At-Rest Passes] {:?}", still_timings.passes());
    assert!(!still_names.contains(&"motion vectors"));
    assert!(!still_names.contains(&"reactive mask"));
    assert!(!still_names.contains(&"taa resolve"));

    // Move one object across 6 frames: velocity & reactive mask passes activate automatically.
    for step in 1..=6_usize {
        if let Some(t) = scene.transform_mut(mover) {
            t.position.x = -1.2 + step as f32 * 0.25;
        }
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &output,
        );
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    let moving_timings = renderer.gpu_timings().expect("moving-frame GPU timings");
    let moving_names: Vec<&str> = moving_timings.passes().iter().map(|p| p.0).collect();
    eprintln!("[Moving Scene Passes] {:?}", moving_timings.passes());
    assert!(moving_names.contains(&"motion vectors"));
    assert!(moving_names.contains(&"reactive mask"));

    // Stop moving: once settled again, both passes drop back to 0.000 ms (absent).
    guard = 0;
    while composer.taa_settling() {
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &output,
        );
        guard += 1;
        assert!(guard < 64, "stopped scene never re-settled");
    }
    for _ in 0..6 {
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &scene,
            &cam,
            &output,
        );
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
    let resettled_timings = renderer.gpu_timings().expect("re-settled GPU timings");
    let resettled_names: Vec<&str> = resettled_timings.passes().iter().map(|p| p.0).collect();
    assert!(!resettled_names.contains(&"motion vectors"));
    assert!(!resettled_names.contains(&"reactive mask"));
}
