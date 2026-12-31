//! GPU-driven compute frustum + [`HiZPyramid`] indirect instance culling regression tests.
//!
//! Runs under both default features (verifying graceful CPU culling fallback) and
//! `--features compute` (verifying `HiZPyramid` mip reductions, persistent GPU instance buffers,
//! frustum compaction, Hi-Z wall occlusion, zero-lag two-phase disocclusion on camera motion and
//! cuts, and pixel-equivalence against CPU culling).

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BatchedMesh, BoxGeometry, Camera, DirectionalLight, InstancedMesh, Mesh,
    PlaneGeometry, Scene, SphereGeometry, StandardMaterial, Transform,
};
use relic_render::{
    EffectComposer, GpuContext, OffscreenTarget, PostProcessConfig, Renderer, TargetFormats,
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

/// Returns `(max_rgb_diff, pixels_differing_over_tolerance)`.
fn compare_rgba(a: &[u8], b: &[u8], tolerance: u8) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0_u8;
    let mut over = 0_usize;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        max_diff = max_diff.max(d);
        if d > tolerance {
            over += 1;
        }
    }
    (max_diff, over)
}

fn assert_pixel_equivalent(label: &str, gpu_rgba: &[u8], cpu_rgba: &[u8]) {
    let (max_diff, over) = compare_rgba(gpu_rgba, cpu_rgba, 2);
    assert!(
        over == 0,
        "{label}: GPU indirect culling differed from CPU culling at {over} pixels (max channel diff = {max_diff})"
    );
}

#[test]
fn gpu_culling_toggle_and_downlevel_fallback() {
    let Some(ctx) = gpu() else { return };
    let formats = TargetFormats::default();
    let mut renderer = Renderer::new(&ctx.device, formats);

    #[cfg(feature = "compute")]
    {
        assert_eq!(
            renderer.gpu_culling(),
            relic_render::supports_compute(&ctx.device)
        );
        renderer.set_gpu_culling(false);
        assert!(!renderer.gpu_culling());
        assert!(renderer.hiz_pyramid().is_none());
        renderer.set_gpu_culling(true);
        assert_eq!(
            renderer.gpu_culling(),
            relic_render::supports_compute(&ctx.device)
        );
    }
    #[cfg(not(feature = "compute"))]
    {
        assert!(!renderer.gpu_culling());
        renderer.set_gpu_culling(true);
        assert!(!renderer.gpu_culling());
    }

    // Verify graceful fallback on a strict WebGL2-style downlevel device (0 storage buffers).
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        return;
    };
    let Ok((dl_device, dl_queue)) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-cull-downlevel-webgl2"),
            required_features: wgpu::Features::empty(),
            required_limits:
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
    else {
        return;
    };

    #[cfg(feature = "compute")]
    assert!(!relic_render::supports_compute(&dl_device));
    let mut dl_renderer = Renderer::new(&dl_device, formats);
    assert!(!dl_renderer.gpu_culling());
    dl_renderer.set_gpu_culling(true);
    assert!(!dl_renderer.gpu_culling());

    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.8));
    let inst = InstancedMesh::from_transforms(
        BoxGeometry::cube(1.0),
        StandardMaterial::dielectric_hex(0x4ea8de, 0.4),
        [Transform::from_xyz(0.0, 0.0, -4.0)],
    );
    scene.add_instanced_mesh(inst);
    let cam = Camera::perspective(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y, 0.9, 1.0, 0.1, 50.0);
    let target = OffscreenTarget::new(&dl_device, 64, 64, formats);
    dl_renderer.render(&dl_device, &dl_queue, &scene, &cam, &target);
    assert_eq!(dl_renderer.stats().instances, 1);
}

#[cfg(feature = "compute")]
fn read_hiz_mip(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    mip: u32,
    w: u32,
    h: u32,
) -> Vec<f32> {
    let row_bytes = w * 4;
    let padded_bpr =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-hiz-mip-readback"),
        size: u64::from(padded_bpr) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: mip,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |r| {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "receiver outlives poll; send failure cannot be handled in callback"
        )]
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll hiz readback");
    rx.recv().expect("recv hiz map").expect("map hiz staging");
    let mapped = staging.get_mapped_range(..).expect("mapped hiz range");
    let mut out = Vec::with_capacity((w * h) as usize);
    for row in 0..h as usize {
        let start = row * padded_bpr as usize;
        let slice = &mapped[start..start + row_bytes as usize];
        out.extend_from_slice(bytemuck::cast_slice::<u8, f32>(slice));
    }
    drop(mapped);
    staging.unmap();
    out
}

#[cfg(feature = "compute")]
#[test]
fn hiz_pyramid_max_z_is_conservative_on_odd_viewports_and_msaa() {
    let Some(ctx) = gpu() else { return };
    if !relic_render::supports_compute(&ctx.device) {
        return;
    }
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Odd non-power-of-two dimensions exercise trailing border-row/column max-folding at every mip.
    for samples in [1_u32, 4_u32] {
        let (w, h) = (137_u32, 89_u32);
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&ctx.device, w, h, formats);
        let mut renderer = Renderer::new(&ctx.device, formats);
        let cam = Camera::perspective(
            Vec3::new(0.0, 0.0, 6.0),
            Vec3::ZERO,
            Vec3::Y,
            0.85,
            w as f32 / h as f32,
            0.5,
            50.0,
        );

        // 1. Full-screen close wall at z = 0 (depth < 1 everywhere) + closer block at z = 3.
        let mut full_wall_scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 1.0));
        full_wall_scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(40.0, 40.0, 0.5),
                StandardMaterial::dielectric_hex(0x8899aa, 0.6),
            )
            .with_transform(Transform::from_xyz(0.0, 0.0, 0.0)),
        );
        full_wall_scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(2.5, 2.0, 0.5),
                StandardMaterial::dielectric_hex(0xddaa55, 0.4),
            )
            .with_transform(Transform::from_xyz(-1.1, 0.7, 3.0)),
        );

        // Without any GPU-culled InstancedMesh/BatchedMesh in view, the renderer must not pay to
        // allocate or dispatch the Hi-Z depth pyramid.
        renderer.render(&ctx.device, &ctx.queue, &full_wall_scene, &cam, &target);
        assert!(
            renderer.hiz_pyramid().is_none(),
            "samples={samples}: non-instanced scenes must skip HiZPyramid construction"
        );

        // Add an occluded GPU-culled InstancedMesh behind the z=0 wall so Hi-Z builds from the
        // regular solid occluders without altering any frontmost depth texel.
        full_wall_scene.add_instanced_mesh(InstancedMesh::from_transforms(
            BoxGeometry::cube(0.5),
            StandardMaterial::dielectric_hex(0x4ea8de, 0.5),
            [Transform::from_xyz(0.0, 0.0, -4.0)],
        ));

        renderer.render(&ctx.device, &ctx.queue, &full_wall_scene, &cam, &target);
        let hiz = renderer
            .hiz_pyramid()
            .expect("HiZPyramid active when GPU-culled instanced batches are drawn");
        assert_eq!(hiz.source_dimensions(), Some((w, h)));
        assert_eq!(hiz.mip_dimensions(0), Some((68, 44)));
        let mip_count = hiz.mip_count();
        assert_eq!(mip_count, 7);
        assert_eq!(hiz.mip_dimensions(mip_count - 1), Some((1, 1)));

        let tex = hiz.texture().expect("HiZ texture allocated");
        let mut levels = Vec::with_capacity(mip_count as usize);
        for mip in 0..mip_count {
            let (mw, mh) = hiz.mip_dimensions(mip).expect("mip dims");
            let data = read_hiz_mip(&ctx.device, &ctx.queue, tex, mip, mw, mh);
            levels.push((mw, mh, data));
        }

        // Full-screen wall sits well in front of the far plane, so global max-Z at 1x1 must be < 0.96,
        // while the closer block region in mip 0 must have strictly smaller depth than the back wall.
        let top_max = levels[(mip_count - 1) as usize].2[0];
        assert!(
            top_max > 0.5 && top_max < 0.96,
            "samples={samples}: expected full-screen wall 1x1 max-Z in (0.5, 0.96), got {top_max}"
        );
        let mip0_min = levels[0].2.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            mip0_min + 0.05 < top_max,
            "samples={samples}: closer block depth ({mip0_min}) should be nearer than wall max ({top_max})"
        );

        // Verify strict conservative max-Z monotony across every parent/child mip pair, including
        // odd-dimension trailing border texels.
        for m in 1..levels.len() {
            let (pw, ph, ref prev) = levels[m - 1];
            let (cw, ch, ref cur) = levels[m];
            assert_eq!(cw, (pw / 2).max(1));
            assert_eq!(ch, (ph / 2).max(1));
            for y in 0..ch {
                let y_end = if y + 1 == ch && (ph & 1) == 1 && ph > 1 {
                    ph
                } else {
                    (y * 2 + 2).min(ph)
                };
                for x in 0..cw {
                    let x_end = if x + 1 == cw && (pw & 1) == 1 && pw > 1 {
                        pw
                    } else {
                        (x * 2 + 2).min(pw)
                    };
                    let mut expected = 0.0_f32;
                    for py in (y * 2).min(ph - 1)..y_end {
                        for px in (x * 2).min(pw - 1)..x_end {
                            expected = expected.max(prev[(py * pw + px) as usize]);
                        }
                    }
                    let got = cur[(y * cw + x) as usize];
                    assert!(
                        (got - expected).abs() <= 1e-6,
                        "samples={samples} mip={m} ({x},{y}): got {got}, expected exact max {expected}"
                    );
                }
            }
        }
    }

    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[test]
fn gpu_frustum_culling_compacts_visible_instances_with_zero_static_reuploads() {
    let Some(ctx) = gpu() else { return };
    let (w, h) = (240_u32, 160_u32);
    let formats = TargetFormats::default();
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut scene = Scene::new()
        .with_background(0x0a0d14)
        .with_ambient_light(AmbientLight::new(0xd0e0ff, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, -0.9, -0.3), 1.4).with_cast_shadow(true),
        );

    // 4 quadrants of 64 boxes = 256 total:
    //   0..64:    directly in front of camera (`z in -16..-8`, `x in -3..3`) -> VISIBLE
    //   64..128:  behind camera (`z in 18..26`) -> FRUSTUM CULLED
    //   128..192: far left (`x in -140..-120`) -> FRUSTUM CULLED
    //   192..256: far right (`x in 120..140`) -> FRUSTUM CULLED
    let mut transforms = Vec::with_capacity(256);
    for i in 0..256_usize {
        let local = i % 64;
        let gx = (local % 8) as f32 - 3.5;
        let gy = ((local / 8) as f32 - 3.5) * 0.55;
        let pos = match i / 64 {
            0 => Vec3::new(gx * 0.75, gy, -12.0 - (local % 3) as f32 * 1.2),
            1 => Vec3::new(gx, gy, 22.0),
            2 => Vec3::new(-130.0 + gx, gy, -12.0),
            _ => Vec3::new(130.0 + gx, gy, -12.0),
        };
        transforms.push(
            Transform::from_translation(pos)
                .with_rotation(Quat::from_rotation_y(i as f32 * 0.17))
                .with_uniform_scale(0.35),
        );
    }
    let mut inst = InstancedMesh::from_transforms(
        BoxGeometry::cube(1.0),
        StandardMaterial::dielectric_hex(0x66b3ff, 0.45),
        transforms,
    );
    for i in 0..256 {
        inst.set_color_at(
            i,
            [
                0.4 + 0.6 * hash(i as i32, 1),
                0.4 + 0.6 * hash(i as i32, 2),
                0.4 + 0.6 * hash(i as i32, 3),
            ],
        );
    }
    // Pre-snapshot spatial index order so we can map compacted BVH slot indices back to original IDs.
    let slot_to_instance: Vec<u32> = inst.spatial_index().order().to_vec();
    let node = scene.add_instanced_mesh(inst);

    let cam = Camera::perspective(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(0.0, 0.0, -12.0),
        Vec3::Y,
        0.75,
        w as f32 / h as f32,
        0.2,
        100.0,
    );

    let gpu_target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let mut gpu_renderer = Renderer::new(&ctx.device, formats);
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &gpu_target);
    assert_eq!(gpu_renderer.stats().uploaded_instances, 256);

    // Static second frame: zero CPU instance re-uploads!
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &gpu_target);
    assert_eq!(gpu_renderer.stats().uploaded_instances, 0);
    let gpu_rgba = gpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback gpu target");

    #[cfg(feature = "compute")]
    if gpu_renderer.gpu_culling() {
        let (counts, vis_slots) = gpu_renderer
            .read_instanced_gpu_cull(&ctx.device, &ctx.queue, node)
            .expect("readback cull counts")
            .expect("instanced node registered");
        assert!(
            counts.total_instances > 0 && counts.total_instances <= 64,
            "expected only front-quadrant instances (<= 64) to survive GPU culling, got {counts:?}"
        );
        assert_eq!(vis_slots.len(), counts.total_instances as usize);
        for &slot in &vis_slots {
            let orig = slot_to_instance[slot as usize];
            assert!(
                orig < 64,
                "off-frustum instance {orig} (slot {slot}) survived GPU frustum culling!"
            );
        }
    }
    #[cfg(not(feature = "compute"))]
    let _ = (node, &slot_to_instance);

    let cpu_target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let mut cpu_renderer = Renderer::new(&ctx.device, formats);
    cpu_renderer.set_gpu_culling(false);
    cpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam, &cpu_target);
    let cpu_rgba = cpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback cpu target");

    assert_pixel_equivalent("frustum-culled quadrants", &gpu_rgba, &cpu_rgba);
    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[test]
fn hiz_occlusion_behind_wall_culls_hidden_instances_and_disoccludes_on_camera_motion() {
    let Some(ctx) = gpu() else { return };
    let (w, h) = (256_u32, 160_u32);
    let formats = TargetFormats::default();
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Scene layout:
    // - Floor plane so shadows cast by hidden instances behind the wall remain visible!
    // - Large opaque wall at z = -4 (`width = 5.4`, `height = 6.5`, `thickness = 0.8`), which
    //   subtends `[-2.7, +2.7] x [0.0, 6.5]` at z = -4: wide enough to 100% occlude all 120
    //   pillars (`x in [-2.86, +2.86]` at z = -10..-13 -> projected `[-1.95, +1.95]` at z = -4)
    //   from `cam_front`, while revealing the rightmost pillars past `x = +2.7` when the camera
    //   strafes to `cam_strafe`.
    let mut scene = Scene::new()
        .with_background(0x0b0f17)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.3))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.85, -0.75, 0.25), 1.6).with_cast_shadow(true),
        );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(80.0, 80.0),
            StandardMaterial::dielectric_hex(0x7c828d, 0.75),
        )
        .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(5.4, 6.5, 0.8),
            StandardMaterial::dielectric_hex(0x3a4252, 0.65),
        )
        .with_transform(Transform::from_xyz(0.0, 3.25, -4.0)),
    );

    let mut hidden_transforms = Vec::with_capacity(120);
    for i in 0..120_usize {
        let col = (i % 12) as f32 - 5.5;
        let row = ((i / 12) % 5) as f32;
        let layer = (i / 60) as f32;
        hidden_transforms.push(Transform::from_xyz(
            col * 0.52,
            0.7 + row * 0.55,
            -10.0 - layer * 3.0,
        ));
    }
    let hidden_node = scene.add_instanced_mesh(InstancedMesh::from_transforms(
        BoxGeometry::new(0.35, 0.45, 0.35),
        StandardMaterial::dielectric_hex(0xff3355, 0.35),
        hidden_transforms,
    ));

    // Also add 16 bright gold spheres *in front* of the wall (`z = -1.5`) in a second InstancedMesh
    // to prove unoccluded foreground instances are never falsely rejected by the wall's Hi-Z!
    let front_transforms = (0..16_usize).map(|i| {
        let col = (i % 8) as f32 - 3.5;
        let row = (i / 8) as f32;
        Transform::from_xyz(col * 0.65, 1.2 + row * 1.1, -1.5)
    });
    let front_node = scene.add_instanced_mesh(InstancedMesh::from_transforms(
        SphereGeometry::new(0.22, 16),
        StandardMaterial::dielectric_hex(0xffcc33, 0.3),
        front_transforms,
    ));

    let aspect = w as f32 / h as f32;
    let cam_front = Camera::perspective(
        Vec3::new(0.0, 2.2, 6.0),
        Vec3::new(0.0, 2.2, -10.0),
        Vec3::Y,
        0.78,
        aspect,
        0.2,
        100.0,
    );

    let gpu_target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let cpu_target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let mut gpu_renderer = Renderer::new(&ctx.device, formats);
    let mut cpu_renderer = Renderer::new(&ctx.device, formats);
    cpu_renderer.set_gpu_culling(false);

    // Frame 1 & Frame 2: steady view directly in front of the occluder wall.
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_front, &gpu_target);
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_front, &gpu_target);
    cpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_front, &cpu_target);

    #[cfg(feature = "compute")]
    if gpu_renderer.gpu_culling() {
        let (hidden_counts, _) = gpu_renderer
            .read_instanced_gpu_cull(&ctx.device, &ctx.queue, hidden_node)
            .expect("readback hidden cull")
            .expect("hidden batch present");
        assert_eq!(
            hidden_counts.total_instances, 0,
            "all 120 frustum-visible pillars behind the wall must be Hi-Z occluded, got {hidden_counts:?}"
        );
        assert_eq!(hidden_counts.early_instances, 0);
        assert_eq!(hidden_counts.late_instances, 0);

        let (front_counts, _) = gpu_renderer
            .read_instanced_gpu_cull(&ctx.device, &ctx.queue, front_node)
            .expect("readback front cull")
            .expect("front batch present");
        assert_eq!(
            front_counts.total_instances, 16,
            "all 16 foreground spheres in front of the wall must survive Hi-Z, got {front_counts:?}"
        );
    }
    #[cfg(not(feature = "compute"))]
    let _ = (hidden_node, front_node);

    let gpu_front = gpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback gpu front");
    let cpu_front = cpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback cpu front");
    assert_pixel_equivalent(
        "occluded behind wall (with cast shadows)",
        &gpu_front,
        &cpu_front,
    );

    // Frame 3: smooth camera strafe to the right (well within continuous motion, NOT a camera cut:
    // eye shifts by 5.2 units out of 16.0 target distance < 8.0, turn < 15 degrees), revealing
    // rightmost pillars around the wall edge on the VERY FIRST moved frame!
    let cam_strafe = Camera::perspective(
        Vec3::new(5.2, 2.2, 5.5),
        Vec3::new(1.5, 2.2, -10.0),
        Vec3::Y,
        0.78,
        aspect,
        0.2,
        100.0,
    );
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_strafe, &gpu_target);
    cpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_strafe, &cpu_target);

    #[cfg(feature = "compute")]
    if gpu_renderer.gpu_culling() {
        let (strafe_counts, _) = gpu_renderer
            .read_instanced_gpu_cull(&ctx.device, &ctx.queue, hidden_node)
            .expect("readback strafe cull")
            .expect("hidden batch present");
        assert!(
            strafe_counts.total_instances > 0 && strafe_counts.total_instances < 120,
            "camera strafe must immediately disocclude newly visible pillars while keeping covered ones culled: {strafe_counts:?}"
        );
        assert!(
            strafe_counts.late_instances > 0,
            "two-phase Phase 2 must catch disoccluded pillars on the first frame of camera motion: {strafe_counts:?}"
        );
    }

    let gpu_strafe = gpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback gpu strafe");
    let cpu_strafe = cpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback cpu strafe");
    assert_pixel_equivalent(
        "first-frame disocclusion on camera strafe",
        &gpu_strafe,
        &cpu_strafe,
    );

    // Frame 4: abrupt camera teleport/cut behind the wall looking back at all 120 pillars.
    let cam_behind = Camera::perspective(
        Vec3::new(0.0, 2.4, -21.0),
        Vec3::new(0.0, 2.0, -10.0),
        Vec3::Y,
        0.82,
        aspect,
        0.2,
        100.0,
    );
    gpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_behind, &gpu_target);
    cpu_renderer.render(&ctx.device, &ctx.queue, &scene, &cam_behind, &cpu_target);

    #[cfg(feature = "compute")]
    if gpu_renderer.gpu_culling() {
        let (behind_counts, _) = gpu_renderer
            .read_instanced_gpu_cull(&ctx.device, &ctx.queue, hidden_node)
            .expect("readback cut cull")
            .expect("hidden batch present");
        assert_eq!(
            behind_counts.total_instances, 120,
            "camera cut behind wall must drop stale Hi-Z and draw all 120 pillars immediately"
        );
    }

    let gpu_behind = gpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback gpu behind");
    let cpu_behind = cpu_target
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("readback cpu behind");
    assert_pixel_equivalent(
        "camera cut disocclusion behind wall",
        &gpu_behind,
        &cpu_behind,
    );

    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[test]
fn gpu_and_cpu_culling_match_across_msaa_composer_nonuniform_transforms_cutout_and_batched_mesh() {
    let Some(ctx) = gpu() else { return };
    let (w, h) = (256_u32, 160_u32);
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut scene = Scene::new()
        .with_background(0x070a10)
        .with_ambient_light(AmbientLight::new(0xb8ccff, 0.28))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, -0.85, -0.35), 1.5).with_cast_shadow(true),
        );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(60.0, 60.0),
            StandardMaterial::dielectric_hex(0x6e7582, 0.72),
        )
        .with_cast_shadow(false),
    );
    // Occluder pillar in the middle of the scatter.
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(3.5, 4.5, 1.2),
            StandardMaterial::dielectric_hex(0x495162, 0.55),
        )
        .with_transform(Transform::from_xyz(0.0, 2.25, -4.5)),
    );

    // 1. Solid InstancedMesh with non-uniform scales, arbitrary 3-axis rotations, per-instance
    //    tints, and hidden zero-scale slots.
    let count = 180_usize;
    let mut inst = InstancedMesh::new(
        BoxGeometry::new(0.6, 1.1, 0.45),
        StandardMaterial::dielectric_hex(0xd8dee9, 0.42),
        count,
    );
    for i in 0..count {
        let k = i as i32;
        if i % 17 == 0 {
            inst.set_matrix_at(i, Mat4::from_scale(Vec3::ZERO));
            continue;
        }
        let pos = Vec3::new(
            (hash(k, 0) - 0.5) * 18.0,
            0.55 + hash(k, 1) * 1.8,
            -2.0 - hash(k, 2) * 20.0,
        );
        let rot = Quat::from_euler(
            relic_core::glam::EulerRot::YXZ,
            hash(k, 3) * std::f32::consts::TAU,
            (hash(k, 4) - 0.5) * 1.4,
            (hash(k, 5) - 0.5) * 1.4,
        );
        let scale = Vec3::new(
            0.5 + hash(k, 6) * 0.9,
            0.6 + hash(k, 7) * 1.1,
            0.5 + hash(k, 8) * 0.9,
        );
        inst.set_matrix_at(i, Mat4::from_scale_rotation_translation(scale, rot, pos));
        inst.set_color_at(
            i,
            [
                0.35 + 0.65 * hash(k, 9),
                0.35 + 0.65 * hash(k, 10),
                0.35 + 0.65 * hash(k, 11),
            ],
        );
    }
    let inst_node = scene.add_instanced_mesh(inst);

    // 2. Alpha-cutout (`alpha_cutoff > 0`, non-solid opaque!) InstancedMesh.
    let mut cutout_mat = StandardMaterial::dielectric_hex(0x88c0d0, 0.5);
    cutout_mat.alpha_cutoff = 0.5;
    cutout_mat.double_sided = true;
    let cutout_inst = InstancedMesh::from_transforms(
        BoxGeometry::new(0.5, 0.8, 0.12),
        cutout_mat,
        (0..24_usize).map(|i| {
            let x = (i as f32 - 11.5) * 0.55;
            Transform::from_xyz(x, 0.9, -6.5 - (i % 3) as f32)
                .with_rotation(Quat::from_rotation_y(i as f32 * 0.3))
        }),
    );
    scene.add_instanced_mesh(cutout_inst);

    // 3. Multi-geometry BatchedMesh.
    let mut batched = BatchedMesh::new(StandardMaterial::dielectric_hex(0xa3be8c, 0.48));
    let g_box = batched.add_geometry(BoxGeometry::cube(0.55));
    let g_sph = batched.add_geometry(SphereGeometry::new(0.32, 16));
    for i in 0..40_usize {
        let g = if i % 2 == 0 { g_box } else { g_sph };
        let x = ((i % 10) as f32 - 4.5) * 1.1;
        let z = -3.0 - (i / 10) as f32 * 2.5;
        let id = batched
            .add_instance(g, Mat4::from_translation(Vec3::new(x, 0.45, z)))
            .expect("batched add_instance") as usize;
        batched.set_color_at(id, [0.8, 0.6 + (i % 3) as f32 * 0.15, 0.5]);
    }
    scene.add_batched_mesh(batched);

    let cam = Camera::perspective(
        Vec3::new(2.2, 3.8, 6.5),
        Vec3::new(0.0, 1.1, -8.0),
        Vec3::Y,
        0.78,
        w as f32 / h as f32,
        0.2,
        120.0,
    );

    // Direct 4x MSAA comparison across initial frame, steady frame (render bundles + 2-phase Hi-Z),
    // parent-node rotation, and partial instance mutation.
    let msaa_formats = TargetFormats {
        samples: 4,
        ..TargetFormats::default()
    };
    let gpu_msaa = OffscreenTarget::new(&ctx.device, w, h, msaa_formats);
    let cpu_msaa = OffscreenTarget::new(&ctx.device, w, h, msaa_formats);
    let mut gpu_r = Renderer::new(&ctx.device, msaa_formats);
    let mut cpu_r = Renderer::new(&ctx.device, msaa_formats);
    cpu_r.set_gpu_culling(false);

    for step in 0..4 {
        if step == 2 {
            // Move parent node only (GPU sync transforms in VRAM without re-uploading local_buf).
            *scene.transform_mut(inst_node).expect("inst transform") =
                Transform::from_xyz(-0.8, 0.15, -0.5).with_rotation(Quat::from_rotation_y(0.28));
        } else if step == 3 {
            // Mutate a handful of individual instances (stale-chunk sync + newly disoccluded prop).
            let m = scene.instanced_mesh_mut(inst_node).expect("inst mut");
            m.set_matrix_at(5, Mat4::from_translation(Vec3::new(1.9, 1.4, -3.0)));
            m.set_color_at(5, [1.0, 0.25, 0.2]);
        }
        gpu_r.render(&ctx.device, &ctx.queue, &scene, &cam, &gpu_msaa);
        cpu_r.render(&ctx.device, &ctx.queue, &scene, &cam, &cpu_msaa);
        let g = gpu_msaa
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("gpu msaa rgba");
        let c = cpu_msaa
            .read_rgba(&ctx.device, &ctx.queue)
            .expect("cpu msaa rgba");
        assert_pixel_equivalent(&format!("4x MSAA multi-feature step {step}"), &g, &c);
    }

    // EffectComposer HDR PostFX (SSAO + Bloom + FXAA) comparison.
    let out_formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let gpu_out = OffscreenTarget::new(&ctx.device, w, h, out_formats);
    let cpu_out = OffscreenTarget::new(&ctx.device, w, h, out_formats);
    let post_cfg = PostProcessConfig::default();
    let mut gpu_comp = EffectComposer::with_config(&ctx.device, w, h, 4, post_cfg);
    let mut cpu_comp = EffectComposer::with_config(&ctx.device, w, h, 4, post_cfg);
    gpu_r.render_with_composer(
        &mut gpu_comp,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam,
        &gpu_out,
    );
    gpu_r.render_with_composer(
        &mut gpu_comp,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam,
        &gpu_out,
    );
    cpu_r.render_with_composer(
        &mut cpu_comp,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam,
        &cpu_out,
    );
    cpu_r.render_with_composer(
        &mut cpu_comp,
        &ctx.device,
        &ctx.queue,
        &scene,
        &cam,
        &cpu_out,
    );

    let g_post = gpu_out
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("gpu composer rgba");
    let c_post = cpu_out
        .read_rgba(&ctx.device, &ctx.queue)
        .expect("cpu composer rgba");
    // FXAA + SSAO quad-derivative silhouette edges have sharp binary thresholds where a 1-ULP
    // difference between GPU quaternion sync + octahedral normals and CPU shading can flip a few
    // edge pixels.
    let (max_diff, over) = compare_rgba(&g_post, &c_post, 2);
    assert!(
        over <= 8 && max_diff <= 10,
        "EffectComposer HDR PostFX: GPU indirect culling differed from CPU culling at {over} pixels (max channel diff = {max_diff})"
    );

    assert!(pollster::block_on(err_scope.pop()).is_none());
}

/// A translucent batch is drawn on the CPU path, which writes its instances into the buffer the
/// GPU culler composes into. Opaque again, with or without instances edited in between, the
/// culler has to compose all of them again.
#[cfg(feature = "compute")]
#[test]
fn a_batch_that_was_translucent_for_a_while_is_drawn_opaque_again() {
    let Some(ctx) = gpu() else { return };
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&ctx.device, 160, 120, formats);
    let opaque = StandardMaterial::dielectric_hex(0xffffff, 0.4);
    let mut faded = StandardMaterial::dielectric_hex(0xff2020, 0.4);
    faded.opacity = 0.5;
    assert!(faded.is_transparent());
    // More than one chunk of instances, so that an edit leaves some of them alone.
    let place = |i: usize, z: f32| {
        Transform::from_xyz((i % 8) as f32 * 0.8 - 2.8, (i / 8) as f32 * 0.8 - 1.6, z)
    };
    let count = 40;
    assert!(count > relic_core::InstanceBvh::CHUNK);

    for edited in [false, true] {
        let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 0.8));
        let node = scene.add_instanced_mesh(InstancedMesh::from_transforms(
            BoxGeometry::cube(0.6),
            opaque,
            (0..count).map(|i| place(i, -6.0)),
        ));
        let mut gpu_renderer = Renderer::new(&ctx.device, formats);
        let mut cpu_renderer = Renderer::new(&ctx.device, formats);
        cpu_renderer.set_gpu_culling(false);
        let mut uploads = Vec::new();
        for frame in 0..9 {
            let mesh = scene.instanced_mesh_mut(node).expect("the batch");
            mesh.material = if (3..5).contains(&frame) {
                faded
            } else {
                opaque
            };
            if edited && frame == 4 {
                mesh.set_transform_at(0, place(0, -5.5));
            }
            let eye = Vec3::X * (0.04 * frame as f32);
            let camera =
                Camera::perspective(eye, eye + Vec3::NEG_Z, Vec3::Y, 0.9, 4.0 / 3.0, 0.1, 50.0);
            let [got, want] = [&mut gpu_renderer, &mut cpu_renderer].map(|renderer| {
                renderer.render(&ctx.device, &ctx.queue, &scene, &camera, &target);
                target
                    .read_rgba(&ctx.device, &ctx.queue)
                    .expect("readback target")
            });
            let label = format!("frame {frame}, edited while translucent: {edited}");
            assert_pixel_equivalent(&label, &got, &want);
            uploads.push(gpu_renderer.stats().uploaded_instances);
        }
        assert_eq!(
            uploads[5], count as u32,
            "every instance is composed again, once"
        );
        assert_eq!(uploads[6..], [0, 0, 0], "a batch at rest writes nothing");
    }
}

#[cfg(feature = "compute")]
#[test]
fn fifty_thousand_instanced_scene_benchmarks_cpu_vs_gpu_hiz_culling() {
    use std::time::Instant;

    let Some(ctx) = gpu() else { return };
    if !relic_render::supports_compute(&ctx.device) {
        return;
    }

    // 50,000 high-detail props (`SphereGeometry(0.45, 24)` ~ 1,100 tris/instance) scattered across
    // a 320m courtyard with architectural occluder walls blocking ~80% of in-frustum props.
    let mut scene = Scene::new()
        .with_background(0x090c12)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.3))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, -0.85, -0.25), 1.4).with_cast_shadow(true),
        );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(500.0, 500.0),
            StandardMaterial::dielectric_hex(0x7c828d, 0.72),
        )
        .with_cast_shadow(false),
    );
    // Foreground building/courtyard walls occluding distant wards behind them.
    for (wx, wz, ww) in [(-12.0_f32, -16.0_f32, 22.0_f32), (12.0, -18.0, 22.0)] {
        scene.add_mesh(
            Mesh::new(
                BoxGeometry::new(ww, 12.0, 1.5),
                StandardMaterial::dielectric_hex(0x414858, 0.65),
            )
            .with_transform(Transform::from_xyz(wx, 6.0, wz)),
        );
    }

    let count = 50_000_usize;
    let inst = InstancedMesh::from_transforms(
        SphereGeometry::new(0.45, 20),
        StandardMaterial::dielectric_hex(0xd0d6e2, 0.45),
        (0..count).map(|i| {
            let k = i as i32;
            Transform::from_xyz(
                (hash(k, 0) - 0.5) * 320.0,
                0.55 + hash(k, 1) * 3.5,
                (hash(k, 2) - 0.5) * 320.0,
            )
            .with_rotation(Quat::from_rotation_y(hash(k, 3) * std::f32::consts::TAU))
        }),
    );
    let node = scene.add_instanced_mesh(inst);

    let (w, h) = (1920_u32, 1080_u32);
    let formats = TargetFormats {
        samples: 4,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&ctx.device, w, h, formats);
    let cam = Camera::perspective(
        Vec3::new(0.0, 3.2, 8.0),
        Vec3::new(0.0, 2.8, -60.0),
        Vec3::Y,
        0.85,
        w as f32 / h as f32,
        0.2,
        500.0,
    );

    let (warmup, samples_n) = if cfg!(debug_assertions) {
        (2_usize, 3_usize)
    } else {
        (6_usize, 24_usize)
    };
    let measure = |gpu_cull: bool, move_parent: bool, scene: &mut Scene| -> (f64, f64) {
        let mut r = Renderer::new(&ctx.device, formats);
        r.set_gpu_culling(gpu_cull);
        let mut times = Vec::with_capacity(samples_n);
        for f in 0..(warmup + samples_n) {
            if move_parent {
                scene.transform_mut(node).expect("parent").position.x = (f as f32 * 0.1).sin();
            }
            let t0 = Instant::now();
            r.render(&ctx.device, &ctx.queue, scene, &cam, &target);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll benchmark frame");
            if f >= warmup {
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if move_parent {
            scene.transform_mut(node).expect("parent").position.x = 0.0;
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        let p90 = times[(times.len() * 9) / 10];
        (median, p90)
    };

    let (cpu_still_med, cpu_still_p90) = measure(false, false, &mut scene);
    let (gpu_still_med, gpu_still_p90) = measure(true, false, &mut scene);
    let (cpu_par_med, cpu_par_p90) = measure(false, true, &mut scene);
    let (gpu_par_med, gpu_par_p90) = measure(true, true, &mut scene);

    eprintln!(
        "50k InstancedMesh 3D+Shadow (1920x1080 4xMSAA, occluded courtyard):\n  still  CPU={cpu_still_med:.3} ms (p90 {cpu_still_p90:.3}) -> GPU+HiZ={gpu_still_med:.3} ms (p90 {gpu_still_p90:.3}) [{:.2}x]\n  parent CPU={cpu_par_med:.3} ms (p90 {cpu_par_p90:.3}) -> GPU+HiZ={gpu_par_med:.3} ms (p90 {gpu_par_p90:.3}) [{:.2}x]",
        cpu_still_med / gpu_still_med.max(1e-6),
        cpu_par_med / gpu_par_med.max(1e-6),
    );
}
