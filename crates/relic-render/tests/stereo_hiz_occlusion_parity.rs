//! Wave 10 Track 10A integration, PSNR parity, and contention-aware Metal GPU timing tests for
//! Single-Pass Multiview (`VK_KHR_multiview`) & Dual-Eye (`wgpu::Features::empty()`) Stereoscopic
//! Two-Phase GPU `HiZPyramid` Occlusion Culling:
//! - Independent 2-layer `HiZPyramid` SPD max-Z reduction across odd non-power-of-two viewports
//!   and `1×` / `4×` MSAA with zero cross-eye bleed.
//! - Dual-eye conservative frustum + Hi-Z culling across whole-draw 8-corner AABBs, auto-instanced
//!   `Scene::meshes` batches, and retained `InstancedMesh` / `BatchedMesh` hierarchies — culling
//!   ONLY when occluded (or outside the frustum) in BOTH eyes so asymmetric binocular parallax
//!   never suffers rivalry or pop-in.
//! - Zero-popping two-phase disocclusion on VR head strafes and instant recovery on camera cuts,
//!   achieving `PSNR > 55 dB` (`99 dB` bit-exact) on both left and right eyes vs unculled stereo.
//! - Strict `wgpu::Features::empty()` + `wgpu::Limits::downlevel_defaults()` (`<= 4` storage
//!   buffers) WebGPU validation compliance.

#![forbid(unsafe_code)]

#[cfg(all(feature = "compute", feature = "xr"))]
use std::collections::BTreeMap;
#[cfg(feature = "xr")]
use std::sync::Arc;
#[cfg(all(feature = "compute", feature = "xr"))]
use std::time::Instant;

#[cfg(any(feature = "compute", feature = "xr"))]
use relic_render::GpuContext;
#[cfg(feature = "compute")]
use relic_render::HiZPyramid;

#[cfg(feature = "xr")]
use {
    relic_core::glam::{Mat4, Quat, Vec3},
    relic_core::math::hash,
    relic_core::{
        AmbientLight, BatchedMesh, BoxGeometry, DirectionalLight, Geometry, InstancedMesh, Mesh,
        PlaneGeometry, Scene, SphereGeometry, StandardMaterial, Texture2D, Transform, XrPose,
        XrStereoViews, torus_mesh,
    },
    relic_render::{
        GpuContextOptions, GpuOcclusionConfig, Renderer, SpaceWarpMotionTarget,
        StereoMultiviewAttachments, StereoOffscreenTargets, TargetFormats, supports_multiview,
        supports_multiview_samples,
    },
};

#[cfg(feature = "compute")]
fn read_hiz_layer_mip(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layer: u32,
    mip: u32,
    w: u32,
    h: u32,
) -> Vec<f32> {
    let row_bytes = w * 4;
    let padded_bpr =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-stereo-hiz-readback"),
        size: u64::from(padded_bpr) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: mip,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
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
        .expect("poll stereo hiz readback");
    rx.recv()
        .expect("recv stereo hiz map")
        .expect("map stereo hiz staging");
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
fn stereo_hiz_pyramid_reduces_two_independent_layers_without_cross_eye_bleed() {
    let Ok(ctx) = GpuContext::headless() else {
        return;
    };
    if !relic_render::supports_compute(&ctx.device) {
        return;
    }
    let err_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

    // Odd non-power-of-two viewport exercises border-row/column max-folding across both layers.
    let (w, h) = (137_u32, 89_u32);
    for samples in [1_u32, 4_u32] {
        let make_depth = |clear_val: f32, layers: u32| {
            let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("test-stereo-hiz-src-depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            for layer in 0..layers {
                let clear = if layers == 2 && layer == 0 {
                    0.325
                } else {
                    clear_val
                };
                let slice_view = tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear-depth-layer"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &slice_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                drop(pass);
            }
            ctx.queue.submit([enc.finish()]);
            tex
        };

        // 1. Test `encode_stereo` from two distinct `D2` depth textures (`1x` and `4x` MSAA).
        let left_tex = make_depth(0.25, 1);
        let right_tex = make_depth(0.875, 1);
        let left_view = left_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let right_view = right_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut hiz = HiZPyramid::try_new(&ctx.device).expect("HiZPyramid supported");
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        hiz.encode_stereo(
            &ctx.device,
            &ctx.queue,
            &mut enc,
            &left_view,
            &right_view,
            w,
            h,
            samples,
        );
        ctx.queue.submit([enc.finish()]);

        assert_eq!(hiz.layer_count(), 2);
        assert_eq!(hiz.source_dimensions(), Some((w, h)));
        assert!(hiz.layer_view(0).is_some() && hiz.layer_view(1).is_some());
        assert!(hiz.array_view().is_some());
        let top_mip = hiz.mip_count() - 1;
        assert_eq!(hiz.mip_dimensions(top_mip), Some((1, 1)));
        let tex = hiz.texture().expect("allocated hiz texture");
        let l_top = read_hiz_layer_mip(&ctx.device, &ctx.queue, tex, 0, top_mip, 1, 1);
        let r_top = read_hiz_layer_mip(&ctx.device, &ctx.queue, tex, 1, top_mip, 1, 1);
        assert!(
            (l_top[0] - 0.25).abs() < 1e-6,
            "samples={samples}: left top mip expected 0.25, got {}",
            l_top[0]
        );
        assert!(
            (r_top[0] - 0.875).abs() < 1e-6,
            "samples={samples}: right top mip expected 0.875, got {}",
            r_top[0]
        );

        // 2. Test `encode_stereo_array` from a 2-layer `D2Array` depth attachment (`samples == 1`,
        //    or `samples == 4` when `MULTISAMPLE_ARRAY` is enabled).
        if samples == 1 {
            let arr_tex = make_depth(0.95, 2);
            let arr_view = arr_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(2),
                ..Default::default()
            });
            let mut enc2 = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            hiz.encode_stereo_array(&ctx.device, &ctx.queue, &mut enc2, &arr_view, w, h, 1);
            ctx.queue.submit([enc2.finish()]);

            let tex2 = hiz.texture().expect("allocated array hiz texture");
            let l2 = read_hiz_layer_mip(&ctx.device, &ctx.queue, tex2, 0, top_mip, 1, 1);
            let r2 = read_hiz_layer_mip(&ctx.device, &ctx.queue, tex2, 1, top_mip, 1, 1);
            assert!((l2[0] - 0.325).abs() < 1e-6);
            assert!((r2[0] - 0.95).abs() < 1e-6);
        }
    }

    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[cfg(feature = "xr")]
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

#[cfg(feature = "xr")]
fn assert_psnr_above(label: &str, actual: &[u8], reference: &[u8], min_db: f64) -> f64 {
    let db = psnr_rgb_db(actual, reference);
    assert!(
        db > min_db,
        "{label}: PSNR {db:.2} dB fell below required {min_db:.1} dB stereo parity threshold"
    );
    db
}

#[cfg(feature = "xr")]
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

#[cfg(feature = "xr")]
type StereoRgba = (Vec<u8>, Vec<u8>);

#[cfg(feature = "xr")]
fn read_multiview_color_layers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color_tex: &wgpu::Texture,
    w: u32,
    h: u32,
) -> StereoRgba {
    let row_bytes = w * 4;
    let bpr =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-stereo-mv-color-readback"),
        size: u64::from(bpr * h * 2),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for layer in 0..2_u32 {
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: u64::from(layer * bpr * h),
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }
    queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "receiver outlives poll; send failure cannot be handled in callback"
        )]
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll multiview readback");
    rx.recv()
        .expect("recv multiview map")
        .expect("map multiview readback");
    let mapped = slice.get_mapped_range().expect("mapped multiview range");
    let layer_stride = (bpr * h) as usize;
    let unpack = |base: usize| {
        let mut rgba = Vec::with_capacity((row_bytes * h) as usize);
        for y in 0..h as usize {
            let start = base + y * bpr as usize;
            rgba.extend_from_slice(&mapped[start..start + row_bytes as usize]);
        }
        rgba
    };
    let left = unpack(0);
    let right = unpack(layer_stride);
    drop(mapped);
    readback.unmap();
    (left, right)
}

/// Builds a rich multi-room VR architectural scene exercising:
/// 1. 36 distinct custom-geometry whole-draw room props (`WholeDrawIndirect`, solid + cutouts)
///    occluded behind a large central masonry wall (`z = -4.2`),
/// 2. 192 auto-instanced `Scene::meshes` spheres (`AutoBatchCompacted`) behind the wall + 32
///    visible foreground spheres,
/// 3. Retained `InstancedMesh` (240 hidden + 24 visible) and multi-geometry `BatchedMesh` props,
/// 4. **Asymmetric binocular rivalry traps**: narrow foreground pillar at `(0.0, 1.8, 1.2)` with a
///    crimson beacon visible ONLY to the left eye (`x = -0.52, z = -1.6`) and an emerald beacon
///    visible ONLY to the right eye (`x = +0.52, z = -1.6`) under realistic/wide VR IPD!
#[cfg(feature = "xr")]
fn build_stereo_multi_room_occlusion_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x090d16)
        .with_ambient_light(AmbientLight::new(0xc8d8ff, 0.32))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.62, 0.85, 0.40), 2.1).with_cast_shadow(true),
        );
    let lattice = scene.add_texture(lattice_cutout_texture());

    // Floor.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(90.0, 90.0),
            StandardMaterial::dielectric_hex(0x555e6d, 0.78),
        )
        .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with_cast_shadow(false),
    );

    // Central foreground room wall (`z = -4.2`, `5.2 m` wide × `7.2 m` tall) occluding the center
    // columns of the back room at `x = 0` while progressively disoccluding columns as the head
    // strafes rightward (`dx = 0.36 m/frame`).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(5.2, 7.2, 0.9),
            StandardMaterial::dielectric_hex(0x3a4354, 0.50),
        )
        .with_xyz(0.0, 3.6, -4.2),
    );

    // Foreground pillar (`x = 0.0, z = 1.0`, width `1.00 m` => `[-0.50, +0.50]`) midway (`t = 0.5`)
    // between the stereo eyes (`z = 4.0`, `IPD = 0.60` => `x_eye = ±0.30`) and the `z = -2.0`
    // beacons (`x = ±0.90`, outer radius `0.16`):
    // - Left beacon `[-1.06, -0.74]` projects at `z = 1.0` to `[-0.68, -0.52]` in Left eye (100%
    //   clear of pillar!) and `[-0.38, -0.22]` in Right eye (100% blocked by pillar!).
    // - Right beacon `[+0.74, +1.06]` projects at `z = 1.0` to `[+0.22, +0.38]` in Left eye (100%
    //   blocked by pillar!) and `[+0.52, +0.68]` in Right eye (100% clear of pillar!).
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(1.00, 3.4, 0.35),
            StandardMaterial::dielectric_hex(0x2a313d, 0.55),
        )
        .with_xyz(0.0, 1.7, 1.0),
    );
    let left_only_beacon = Arc::new(BoxGeometry::new(0.24, 0.90, 0.24).to_mesh_data());
    scene.add_mesh(
        Mesh::new(
            Geometry::Custom(left_only_beacon),
            StandardMaterial::emissive_hex(0xff0010, 2.5),
        )
        .with_xyz(-0.90, 1.85, -2.0),
    );
    let right_only_beacon = Arc::new(BoxGeometry::new(0.24, 0.90, 0.24).to_mesh_data());
    scene.add_mesh(
        Mesh::new(
            Geometry::Custom(right_only_beacon),
            StandardMaterial::emissive_hex(0x00ff20, 2.5),
        )
        .with_xyz(0.90, 1.85, -2.0),
    );

    // 36 distinct custom MeshData draws (`~9,200` tris each => `~331,000` tris) behind the wall
    // (`x in [-1.76, +1.76]`, `z in [-10.5, -13.5]`).
    for i in 0..36_usize {
        let col = (i % 9) as f32 - 4.0;
        let row = ((i / 9) % 4) as f32;
        let unique_mesh = Arc::new(torus_mesh(0.20, 0.075, 32, 48));
        let mat = if i % 6 == 5 {
            StandardMaterial::dielectric_hex(0xffffff, 0.45)
                .with_albedo_map(lattice)
                .with_alpha_cutoff(0.5)
                .with_alpha_to_coverage(i % 12 == 5)
                .with_double_sided(true)
        } else {
            StandardMaterial::dielectric_hex(0xe25868, 0.35 + (i % 3) as f32 * 0.12)
        };
        scene.add_mesh(
            Mesh::new(Geometry::Custom(unique_mesh), mat).with_transform(
                Transform::from_xyz(col * 0.44, 0.8 + row * 0.68, -10.5 - (i % 3) as f32 * 1.5)
                    .with_rotation(Quat::from_rotation_y(i as f32 * 0.25)),
            ),
        );
    }

    // Auto-instanced large mesh batch (`224` spheres × `1,152` tris = `258,048` tris > `200,000`):
    // 192 hidden behind wall (`x in [-1.8, +1.8]`) + 32 flanking in foreground.
    let shared_sphere = SphereGeometry::new(0.20, 24);
    let gold = StandardMaterial::metal_hex(0xdab668, 0.25);
    for i in 0..192_usize {
        let col = (i % 16) as f32 - 7.5;
        let row = ((i / 16) % 4) as f32;
        let layer = (i / 64) as f32;
        scene.add_mesh(Mesh::new(shared_sphere.clone(), gold).with_xyz(
            col * 0.24,
            0.7 + row * 0.65,
            -9.5 - layer * 1.8,
        ));
    }
    for i in 0..32_usize {
        let side = if i < 16 { -1.0 } else { 1.0 };
        let k = (i % 16) as f32;
        scene.add_mesh(Mesh::new(shared_sphere.clone(), gold).with_xyz(
            side * (1.25 + (k % 4.0) * 0.35),
            0.65 + (k / 4.0).floor() * 0.55,
            -2.2,
        ));
    }

    // Retained `InstancedMesh` (`240` hidden behind wall + `24` visible in front).
    let mut inst_transforms = Vec::with_capacity(264);
    for i in 0..240_i32 {
        inst_transforms.push(Transform::from_xyz(
            (hash(i, 1) - 0.5) * 3.4,
            0.6 + hash(i, 2) * 3.8,
            -9.0 - hash(i, 3) * 12.0,
        ));
    }
    for i in 0..24_i32 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        inst_transforms.push(Transform::from_xyz(
            side * (1.0 + hash(i, 4) * 1.2),
            0.5 + hash(i, 5) * 2.2,
            -2.4,
        ));
    }
    scene.add_instanced_mesh(InstancedMesh::from_transforms(
        BoxGeometry::cube(0.24),
        StandardMaterial::dielectric_hex(0x5aa9e6, 0.38),
        inst_transforms,
    ));

    // Retained `BatchedMesh` behind the wall.
    let mut batched = BatchedMesh::new(StandardMaterial::dielectric_hex(0xa876e8, 0.42));
    let g_box = batched.add_geometry(BoxGeometry::cube(0.28));
    let g_sph = batched.add_geometry(SphereGeometry::new(0.18, 12));
    for i in 0..32_i32 {
        let g = if i % 2 == 0 { g_box } else { g_sph };
        batched.add_instance(
            g,
            Transform::from_xyz((i as f32 - 15.5) * 0.14, 1.4, -11.5).local_matrix(),
        );
    }
    scene.add_batched_mesh(batched);

    scene
}

#[cfg(feature = "xr")]
#[test]
fn multiview_stereo_two_phase_hiz_achieves_above_55db_on_both_eyes_without_binocular_rivalry() {
    let opts = GpuContextOptions::new()
        .with_compute(true)
        .with_multiview(true);
    let Ok(gpu) = GpuContext::headless_with(opts) else {
        return;
    };
    if !supports_multiview(&gpu.device) {
        return;
    }

    let scene = build_stereo_multi_room_occlusion_scene();
    let (w, h) = (256_u32, 192_u32);
    // Asymmetric outward-canted OpenXR per-eye FOVs + 0.60 m IPD matching our exact `t = 0.5`
    // pillar binocular-rivalry geometry (`z_eye = 4.0`, `z_pillar = 1.0`, `z_beacon = -2.0`).
    let aspect = w as f32 / h as f32;
    let views_at = |pos: Vec3, yaw: f32| {
        XrStereoViews::from_head_pose_asymmetric(
            XrPose::new(pos, Quat::from_rotation_y(yaw)),
            0.60,
            0.88,
            aspect,
            0.08,
        )
        .with_clip_planes(0.2, 120.0)
    };
    let views_front = views_at(Vec3::new(0.0, 1.85, 4.0), 0.0);
    let views_cut_behind = views_at(Vec3::new(0.0, 2.2, -22.0), std::f32::consts::PI);

    for samples in [1_u32, 4_u32] {
        if !supports_multiview_samples(&gpu.device, samples) {
            continue;
        }
        let err_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let make_color_array = |label: &str| {
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 2,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: formats.color,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(2),
                ..Default::default()
            });
            (tex, view)
        };
        let (gpu_color_tex, gpu_color_view) = make_color_array("test-mv-gpu-hiz-color");
        let (cpu_color_tex, cpu_color_view) = make_color_array("test-mv-cpu-ref-color");
        let gpu_att = StereoMultiviewAttachments::new(&gpu.device, w, h, formats);
        let cpu_att = StereoMultiviewAttachments::new(&gpu.device, w, h, formats);

        // Quarter-res SpaceWarp multiview targets to verify indirect motion-pass compatibility.
        let (sw_w, sw_h) = (w / 4, h / 4);
        let sw_motion_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-hiz-sw-motion"),
            size: wgpu::Extent3d {
                width: sw_w,
                height: sw_h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let sw_motion_view = sw_motion_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let sw_depth_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-mv-hiz-sw-depth"),
            size: wgpu::Extent3d {
                width: sw_w,
                height: sw_h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.depth,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let sw_depth_view = sw_depth_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });

        let mut gpu_r = Renderer::new(&gpu.device, formats);
        let mut cpu_r = Renderer::new(&gpu.device, formats);
        cpu_r.set_gpu_culling(false);
        assert!(gpu_r.can_encode_stereo_multiview(&gpu.device, &scene));

        let render_pair = |gpu_r: &mut Renderer,
                           cpu_r: &mut Renderer,
                           views: &XrStereoViews|
         -> (StereoRgba, StereoRgba) {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            gpu_r.encode_stereo_multiview_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                views,
                gpu_att.target(&gpu_color_view),
            );
            gpu_r.encode_space_warp_motion_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                views,
                SpaceWarpMotionTarget::Multiview {
                    motion_array: &sw_motion_view,
                    depth_array: &sw_depth_view,
                },
            );
            cpu_r.encode_stereo_multiview_into(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &scene,
                views,
                cpu_att.target(&cpu_color_view),
            );
            gpu.queue.submit([enc.finish()]);
            let g = read_multiview_color_layers(&gpu.device, &gpu.queue, &gpu_color_tex, w, h);
            let c = read_multiview_color_layers(&gpu.device, &gpu.queue, &cpu_color_tex, w, h);
            (g, c)
        };

        // Frames 0..3: cold Frame-0 stereo Hi-Z seed -> two-phase settle -> static 0-dispatch reuse.
        for f in 0..3 {
            let ((g_l, g_r), (c_l, c_r)) = render_pair(&mut gpu_r, &mut cpu_r, &views_front);
            let db_l = assert_psnr_above(
                &format!("multiview {samples}x front frame {f} LEFT"),
                &g_l,
                &c_l,
                55.0,
            );
            let db_r = assert_psnr_above(
                &format!("multiview {samples}x front frame {f} RIGHT"),
                &g_r,
                &c_r,
                55.0,
            );
            if f == 2 {
                eprintln!(
                    "multiview {samples}x steady-state PSNR: left={db_l:.2} dB, right={db_r:.2} dB"
                );
            }
        }

        // Verify asymmetric binocular beacons actually rendered only in their respective eyes!
        {
            let ((g_l, g_r), _) = render_pair(&mut gpu_r, &mut cpu_r, &views_front);
            let count_crimson = |rgba: &[u8]| {
                rgba.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| {
                        p[0] > 210
                            && p[0] > p[1].saturating_add(95)
                            && p[0] > p[2].saturating_add(95)
                    })
                    .count()
            };
            let count_emerald = |rgba: &[u8]| {
                rgba.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| {
                        p[1] > 210
                            && p[1] > p[0].saturating_add(95)
                            && p[1] > p[2].saturating_add(75)
                    })
                    .count()
            };
            assert!(
                count_crimson(&g_l) > 10 && count_crimson(&g_r) == 0,
                "samples={samples}: left-eye-only crimson beacon must survive dual-eye Hi-Z without appearing in right eye (L={}, R={})",
                count_crimson(&g_l),
                count_crimson(&g_r),
            );
            assert!(
                count_emerald(&g_r) > 10 && count_emerald(&g_l) == 0,
                "samples={samples}: right-eye-only emerald beacon must survive dual-eye Hi-Z without appearing in left eye (L={}, R={})",
                count_emerald(&g_l),
                count_emerald(&g_r),
            );
        }

        #[cfg(feature = "compute")]
        if gpu_r.gpu_culling() {
            let hiz = gpu_r
                .hiz_pyramid()
                .expect("2-layer stereo HiZPyramid active");
            assert_eq!(hiz.layer_count(), 2);
            let occ = gpu_r
                .read_gpu_occlusion_stats(&gpu.device, &gpu.queue)
                .expect("stereo multiview occlusion stats");
            assert!(
                occ.culled_draws >= 34,
                "samples={samples}: expected >= 34 of 36 wall-occluded room draws culled in both eyes, got {occ:?}"
            );
            assert!(
                occ.culled_instances >= 400,
                "samples={samples}: expected >= 400 occluded auto-batch + InstancedMesh + BatchedMesh instances culled, got {occ:?}"
            );
        }

        // Multi-frame smooth VR head strafe (`dx = 0.38 m/frame < 0.50 m` cut threshold) peeking
        // around the right edge of the central wall: Phase 2 must disocclude newly revealed
        // back-room draws & instances on the VERY FIRST frame they peek out (`PSNR > 55 dB`)!
        #[cfg(feature = "compute")]
        let (mut total_late_draws, mut total_late_insts) = (0_u32, 0_u32);
        #[cfg(not(feature = "compute"))]
        let (total_late_draws, total_late_insts) = (0_u32, 0_u32);
        let mut min_strafe_l = 99.0_f64;
        let mut min_strafe_r = 99.0_f64;
        for step in 1..=8_u32 {
            let x = step as f32 * 0.38;
            let views_step = views_at(Vec3::new(x, 1.85, 4.0), 0.04 * step as f32);
            let ((gs_l, gs_r), (cs_l, cs_r)) = render_pair(&mut gpu_r, &mut cpu_r, &views_step);
            #[cfg(feature = "compute")]
            if gpu_r.gpu_culling() {
                let occ_step = gpu_r
                    .read_gpu_occlusion_stats(&gpu.device, &gpu.queue)
                    .expect("stereo strafe occlusion stats");
                total_late_draws += occ_step.late_disoccluded_draws;
                total_late_insts += occ_step.late_disoccluded_instances;
                if step == 4 {
                    assert!(
                        occ_step.culled_draws > 0,
                        "samples={samples}: draws still hidden behind wall in both eyes must stay culled mid-strafe: {occ_step:?}"
                    );
                }
            }
            let dl = assert_psnr_above(
                &format!("multiview {samples}x head-strafe step {step} LEFT"),
                &gs_l,
                &cs_l,
                55.0,
            );
            let dr = assert_psnr_above(
                &format!("multiview {samples}x head-strafe step {step} RIGHT"),
                &gs_r,
                &cs_r,
                55.0,
            );
            min_strafe_l = min_strafe_l.min(dl);
            min_strafe_r = min_strafe_r.min(dr);
        }
        #[cfg(feature = "compute")]
        if gpu_r.gpu_culling() {
            assert!(
                total_late_draws > 0 && total_late_insts > 0,
                "samples={samples}: Phase 2 must disocclude newly revealed stereo draws ({total_late_draws}) and instances ({total_late_insts}) during head strafe"
            );
        }
        eprintln!(
            "multiview {samples}x head-strafe disocclusion min PSNR: left={min_strafe_l:.2} dB, right={min_strafe_r:.2} dB (late_draws={total_late_draws}, late_insts={total_late_insts})"
        );

        // Instant VR teleport behind the wall: all back-room objects immediately visible (`PSNR > 55 dB`).
        let ((gc_l, gc_r), (cc_l, cc_r)) = render_pair(&mut gpu_r, &mut cpu_r, &views_cut_behind);
        assert_psnr_above(
            &format!("multiview {samples}x teleport cut LEFT"),
            &gc_l,
            &cc_l,
            55.0,
        );
        assert_psnr_above(
            &format!("multiview {samples}x teleport cut RIGHT"),
            &gc_r,
            &cc_r,
            55.0,
        );

        assert!(
            pollster::block_on(err_scope.pop()).is_none(),
            "multiview {samples}x stereo two-phase Hi-Z emitted validation error"
        );
    }
}

/// What a headset draws without a depth pre-pass (the usual setting on a tile-based GPU): a roller
/// shutter whose slats are placed again every frame and never culled, next to a culled batch.
/// There is no depth to test occlusion against, so nothing may depend on draws the GPU counts, and
/// the picture is the one of the CPU path, also after the pre-pass was on for a while.
#[cfg(all(feature = "compute", feature = "xr"))]
#[test]
fn stereo_without_a_depth_prepass_draws_its_instances_directly() {
    let opts = GpuContextOptions::new()
        .with_compute(true)
        .with_multiview(true);
    let Ok(gpu) = GpuContext::headless_with(opts) else {
        return;
    };
    if !supports_multiview(&gpu.device) {
        return;
    }
    let err_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

    let slat = |x: f32, i: usize| {
        Mat4::from_translation(Vec3::new(x, (i as f32).mul_add(0.06, -0.66), 0.0))
    };
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let sides = [(-0.8_f32, false), (0.8, true)].map(|(x, culled)| {
        let mut slats = InstancedMesh::from_matrices(
            BoxGeometry::new(0.7, 0.05, 0.1),
            StandardMaterial::dielectric_hex(0xffffff, 0.8).with_double_sided(true),
            (0..23).map(|i| slat(x, i)),
        )
        .with_frustum_culled(culled);
        for i in 0..23 {
            slats.set_color_at(i, [0.9, 0.8, 0.7]);
        }
        (scene.add_instanced_mesh(slats), x)
    });

    let (w, h) = (128_u32, 128_u32);
    let formats = TargetFormats::default();
    let array = |label, format, size: u32, usage| {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        (tex, view)
    };
    let (color, color_view) = array(
        "test-shutter-color",
        formats.color,
        w,
        wgpu::TextureUsages::COPY_SRC,
    );
    let none = wgpu::TextureUsages::empty();
    let motion_format = wgpu::TextureFormat::Rgba16Float;
    let (_, motion) = array("test-shutter-motion", motion_format, 32, none);
    let (_, motion_depth) = array("test-shutter-motion-depth", formats.depth, 32, none);
    let attachments = StereoMultiviewAttachments::new(&gpu.device, w, h, formats);
    let views = XrStereoViews::from_head_pose(
        XrPose::from_position(Vec3::new(0.0, 0.0, 3.0)),
        0.064,
        1.0,
        1.0,
    );
    let mut frame = |renderer: &mut Renderer| {
        for (node, x) in sides {
            let slats = scene.instanced_mesh_mut(node).expect("the slats are there");
            slats.refit_matrices(|i, matrix| *matrix = slat(x, i));
        }
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.encode_stereo_multiview_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &views,
            attachments.target(&color_view),
        );
        renderer.encode_space_warp_motion_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &views,
            SpaceWarpMotionTarget::Multiview {
                motion_array: &motion,
                depth_array: &motion_depth,
            },
        );
        gpu.queue.submit([encoder.finish()]);
        read_multiview_color_layers(&gpu.device, &gpu.queue, &color, w, h)
    };

    let mut cpu = Renderer::new(&gpu.device, formats);
    cpu.set_gpu_culling(false);
    cpu.set_depth_prepass(false);
    let (left, right) = frame(&mut cpu);
    let lit = |rgba: &[u8], half: usize| {
        let pixels = rgba.as_chunks::<4>().0;
        let there = |(i, p): (usize, &[u8; 4])| (i % 128) / 64 == half && p[1] > 60;
        pixels.iter().enumerate().filter(|&p| there(p)).count()
    };
    for half in 0..2 {
        assert!(lit(&left, half) > 500 && lit(&right, half) > 500);
    }

    let mut renderer = Renderer::new(&gpu.device, formats);
    if !renderer.gpu_culling() {
        return;
    }
    renderer.set_depth_prepass(false);
    for _ in 0..3 {
        let (l, r) = frame(&mut renderer);
        assert_psnr_above("shutter LEFT", &l, &left, 55.0);
        assert_psnr_above("shutter RIGHT", &r, &right, 55.0);
        for (node, _) in sides {
            let counted = renderer
                .read_instanced_gpu_cull(&gpu.device, &gpu.queue, node)
                .expect("read the counts of the GPU");
            assert!(
                counted.is_none(),
                "stereo without a depth pre-pass must not draw what the GPU counts: {counted:?}"
            );
        }
    }
    // The pre-pass brings the GPU back, and leaves nothing behind when it goes.
    for prepass in [true, true, false, false, true, false] {
        renderer.set_depth_prepass(prepass);
        let (l, r) = frame(&mut renderer);
        assert_psnr_above("shutter LEFT, pre-pass changed", &l, &left, 55.0);
        assert_psnr_above("shutter RIGHT, pre-pass changed", &r, &right, 55.0);
    }
    let counted = renderer
        .read_instanced_gpu_cull(&gpu.device, &gpu.queue, sides[0].0)
        .expect("read the counts of the GPU");
    assert!(counted.is_some_and(|(counts, _)| counts.total_instances == 23));

    // The same with one pass for each eye.
    let targets = StereoOffscreenTargets::new(&gpu.device, w, h, formats);
    let pictures = [&mut cpu, &mut renderer].map(|renderer| {
        renderer.set_depth_prepass(false);
        renderer.render_stereo(&gpu.device, &gpu.queue, &scene, &views, &targets);
        let eyes = targets.read_rgba(&gpu.device, &gpu.queue);
        eyes.expect("read both eyes")
    });
    let [(cl, cr), (gl, gr)] = &pictures;
    assert!(lit(cl, 0) > 500 && lit(cr, 1) > 500);
    assert_psnr_above("shutter LEFT, a pass for each eye", gl, cl, 55.0);
    assert_psnr_above("shutter RIGHT, a pass for each eye", gr, cr, 55.0);
    assert!(pollster::block_on(err_scope.pop()).is_none());
}

#[cfg(feature = "xr")]
#[test]
fn downlevel_features_empty_stereo_two_phase_hiz_culls_and_disoccludes_above_55db() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        return;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("stereo-hiz-downlevel-4-storage-features-empty"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        ..Default::default()
    })) else {
        return;
    };
    assert_eq!(device.features(), wgpu::Features::empty());
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 4);
    let err_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let scene = build_stereo_multi_room_occlusion_scene();
    let (w, h) = (192_u32, 144_u32);
    let formats = TargetFormats::default();
    let gpu_targets = StereoOffscreenTargets::new(&device, w, h, formats);
    let cpu_targets = StereoOffscreenTargets::new(&device, w, h, formats);

    let mut gpu_r = Renderer::new(&device, formats);
    gpu_r.set_gpu_occlusion_config(GpuOcclusionConfig::aggressive());
    let mut cpu_r = Renderer::new(&device, formats);
    cpu_r.set_gpu_culling(false);

    let dl_views_at = |x: f32, yaw: f32| {
        XrStereoViews::from_head_pose(
            XrPose::new(Vec3::new(x, 1.85, 4.0), Quat::from_rotation_y(yaw)),
            0.60,
            0.88,
            w as f32 / h as f32,
        )
        .with_clip_planes(0.2, 120.0)
    };
    let views_front = dl_views_at(0.0, 0.0);

    for f in 0..2 {
        gpu_r.render_stereo(&device, &queue, &scene, &views_front, &gpu_targets);
        cpu_r.render_stereo(&device, &queue, &scene, &views_front, &cpu_targets);
        let (gl, gr) = gpu_targets.read_rgba(&device, &queue).expect("read gpu");
        let (cl, cr) = cpu_targets.read_rgba(&device, &queue).expect("read cpu");
        assert_psnr_above(&format!("downlevel front {f} LEFT"), &gl, &cl, 55.0);
        assert_psnr_above(&format!("downlevel front {f} RIGHT"), &gr, &cr, 55.0);
    }

    #[cfg(feature = "compute")]
    if gpu_r.gpu_culling() {
        assert_eq!(
            gpu_r.hiz_pyramid().map(HiZPyramid::layer_count),
            Some(2),
            "Features::empty() stereo must build 2-layer HiZPyramid"
        );
        let occ = gpu_r
            .read_gpu_occlusion_stats(&device, &queue)
            .expect("downlevel stereo occlusion stats");
        assert!(
            occ.culled_draws >= 34 && occ.culled_instances >= 400,
            "Features::empty() + downlevel_defaults() stereo must cull occluded draws/instances: {occ:?}"
        );
    }

    #[cfg(feature = "compute")]
    let (mut dl_late_draws, mut dl_late_insts) = (0_u32, 0_u32);
    #[cfg(not(feature = "compute"))]
    let (dl_late_draws, dl_late_insts) = (0_u32, 0_u32);
    let mut dl_l = 99.0_f64;
    let mut dl_r = 99.0_f64;
    for step in 1..=7_u32 {
        let vs = dl_views_at(step as f32 * 0.38, 0.04 * step as f32);
        gpu_r.render_stereo(&device, &queue, &scene, &vs, &gpu_targets);
        cpu_r.render_stereo(&device, &queue, &scene, &vs, &cpu_targets);
        #[cfg(feature = "compute")]
        if gpu_r.gpu_culling() {
            let occ_s = gpu_r
                .read_gpu_occlusion_stats(&device, &queue)
                .expect("downlevel strafe stats");
            dl_late_draws += occ_s.late_disoccluded_draws;
            dl_late_insts += occ_s.late_disoccluded_instances;
        }
        let (gsl, gsr) = gpu_targets.read_rgba(&device, &queue).expect("read strafe");
        let (csl, csr) = cpu_targets.read_rgba(&device, &queue).expect("read strafe");
        dl_l = dl_l.min(assert_psnr_above("downlevel strafe LEFT", &gsl, &csl, 55.0));
        dl_r = dl_r.min(assert_psnr_above(
            "downlevel strafe RIGHT",
            &gsr,
            &csr,
            55.0,
        ));
    }
    #[cfg(feature = "compute")]
    if gpu_r.gpu_culling() {
        assert!(
            dl_late_draws > 0 || dl_late_insts > 0,
            "Features::empty() Phase 2 must catch disoccluded stereo draws/instances during head strafe (draws={dl_late_draws}, insts={dl_late_insts})"
        );
    }
    eprintln!(
        "Features::empty() + Limits::downlevel_defaults() stereo min PSNR: left={dl_l:.2} dB, right={dl_r:.2} dB (late_draws={dl_late_draws}, late_insts={dl_late_insts})"
    );

    assert!(
        pollster::block_on(err_scope.pop()).is_none(),
        "two-phase stereo Hi-Z must execute with zero validation errors under Features::empty() + Limits::downlevel_defaults()"
    );
}

#[cfg(all(feature = "compute", feature = "xr"))]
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

#[cfg(all(feature = "compute", feature = "xr"))]
#[test]
fn paired_stereo_multiview_hiz_detailed_timings_benchmark() {
    use relic_render::GpuTimingDetail;

    let opts = GpuContextOptions::new()
        .with_compute(true)
        .with_gpu_timings(true)
        .with_multiview(true);
    let Ok(ctx) = GpuContext::headless_with(opts) else {
        return;
    };
    if !relic_render::supports_compute(&ctx.device) || !supports_multiview(&ctx.device) {
        return;
    }

    // Quest-3-class 1832×1920 per eye (2 layers = 7.03M stereo pixels!) in `--release`; compact in debug.
    let (w, h) = if cfg!(debug_assertions) {
        (384_u32, 384_u32)
    } else {
        (1832_u32, 1920_u32)
    };
    let (warmup, frames) = if cfg!(debug_assertions) {
        (2_usize, 4_usize)
    } else {
        (10_usize, 28_usize)
    };
    let samples = if supports_multiview_samples(&ctx.device, 4) {
        4_u32
    } else {
        1_u32
    };
    let aspect = w as f32 / h as f32;

    // --- Workload 1: Multi-Draw VR Architectural Rooms (144 high-poly draws + 16 cutouts) ---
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

    // --- Workload 2: Auto-Instanced High-Poly VR Rooms (1,024 Scene::meshes props) ---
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

    // --- Workload 3: 50,000 InstancedMesh VR Courtyard + 3-CSM Shadows ---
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
        insts.push(Transform::from_xyz(
            (hash(i, 10) - 0.5) * 18.0,
            hash(i, 11) * 7.5 + 0.3,
            -8.0 - hash(i, 12) * 55.0,
        ));
    }
    for i in 0..1_500_i32 {
        insts.push(Transform::from_xyz(
            (hash(i, 20) - 0.5) * 7.0,
            hash(i, 21) * 3.8 + 0.3,
            -1.8 - hash(i, 22) * 2.2,
        ));
    }
    inst_scene.add_instanced_mesh(InstancedMesh::from_transforms(
        SphereGeometry::new(0.16, 12),
        StandardMaterial::dielectric_hex(0x6fb1f5, 0.35),
        insts,
    ));

    let formats = TargetFormats {
        samples,
        ..TargetFormats::default()
    };
    let make_color_array = |label: &str| {
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        })
    };
    let gpu_color_view = make_color_array("bench-mv-gpu-color");
    let cpu_color_view = make_color_array("bench-mv-cpu-color");
    let gpu_att = StereoMultiviewAttachments::new(&ctx.device, w, h, formats);
    let cpu_att = StereoMultiviewAttachments::new(&ctx.device, w, h, formats);

    eprintln!(
        "\n=== Stereo Multiview ({w}x{h}x2, {samples}x MSAA) Paired Interleaved Metal Benchmark ==="
    );
    for (name, scene, strafe_amp) in [
        (
            "1a. Multi-Draw VR Arch Rooms (144 draws + 16 cutouts, static)",
            &arch_scene,
            0.0_f32,
        ),
        (
            "1b. Multi-Draw VR Arch Rooms (144 draws + 16 cutouts, head-strafing)",
            &arch_scene,
            1.6_f32,
        ),
        (
            "2a. Auto-Instanced High-Poly VR Rooms (1,024 props, static)",
            &auto_scene,
            0.0_f32,
        ),
        (
            "2b. Auto-Instanced High-Poly VR Rooms (1,024 props, head-strafing)",
            &auto_scene,
            1.6_f32,
        ),
        (
            "3. 50k InstancedMesh VR Courtyard + 3-CSM Shadows (head-strafing)",
            &inst_scene,
            1.8_f32,
        ),
    ] {
        let mut gpu_r = Renderer::new(&ctx.device, formats);
        let mut cpu_r = Renderer::new(&ctx.device, formats);
        gpu_r.set_hdr_output(false);
        cpu_r.set_hdr_output(false);
        cpu_r.set_gpu_culling(false);
        gpu_r.configure_stereo_multiview(&ctx.device, formats);
        cpu_r.configure_stereo_multiview(&ctx.device, formats);
        gpu_r.set_gpu_timing_detail(&ctx.queue, GpuTimingDetail::Detailed);
        gpu_r.set_gpu_timings(&ctx.queue, true);
        cpu_r.set_gpu_timing_detail(&ctx.queue, GpuTimingDetail::Detailed);
        cpu_r.set_gpu_timings(&ctx.queue, true);

        let mut gpu_wall_ms = Vec::with_capacity(frames);
        let mut cpu_wall_ms = Vec::with_capacity(frames);
        let mut gpu_passes: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
        let mut cpu_passes: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
        let mut gpu_totals = Vec::new();
        let mut cpu_totals = Vec::new();
        let mut last_g_frame = 0;
        let mut last_c_frame = 0;

        // Interleave baseline vs Stereo Hi-Z frame-by-frame (alternating even/odd order) to
        // neutralize background GPU/thermal contention.
        for f in 0..(warmup + frames) {
            let x = if strafe_amp > 0.0 {
                (f as f32 * 0.14).sin() * strafe_amp
            } else {
                0.0
            };
            let views = XrStereoViews::from_head_pose(
                XrPose::from_position(Vec3::new(x, 2.2, 4.2)),
                0.064,
                0.88,
                aspect,
            )
            .with_clip_planes(0.2, 90.0);

            let run_cpu = |cpu_r: &mut Renderer| -> f64 {
                let tc = Instant::now();
                let mut enc = ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                cpu_r.encode_stereo_multiview_into(
                    &ctx.device,
                    &ctx.queue,
                    &mut enc,
                    scene,
                    &views,
                    cpu_att.target(&cpu_color_view),
                );
                ctx.queue.submit([enc.finish()]);
                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll cpu");
                tc.elapsed().as_secs_f64() * 1000.0
            };
            let run_gpu = |gpu_r: &mut Renderer| -> f64 {
                let tg = Instant::now();
                let mut enc = ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                gpu_r.encode_stereo_multiview_into(
                    &ctx.device,
                    &ctx.queue,
                    &mut enc,
                    scene,
                    &views,
                    gpu_att.target(&gpu_color_view),
                );
                ctx.queue.submit([enc.finish()]);
                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll gpu");
                tg.elapsed().as_secs_f64() * 1000.0
            };

            let (dt_c, dt_g) = if f % 2 == 0 {
                (run_cpu(&mut cpu_r), run_gpu(&mut gpu_r))
            } else {
                let g = run_gpu(&mut gpu_r);
                let c = run_cpu(&mut cpu_r);
                (c, g)
            };

            if f >= warmup {
                cpu_wall_ms.push(dt_c);
                gpu_wall_ms.push(dt_g);
                if let Some(t) = cpu_r.gpu_timings()
                    && t.frame() > last_c_frame
                {
                    last_c_frame = t.frame();
                    cpu_totals.push(t.total_ms());
                    for &(name, ms) in t.passes() {
                        cpu_passes.entry(name).or_default().push(ms);
                    }
                }
                if let Some(t) = gpu_r.gpu_timings()
                    && t.frame() > last_g_frame
                {
                    last_g_frame = t.frame();
                    gpu_totals.push(t.total_ms());
                    for &(name, ms) in t.passes() {
                        gpu_passes.entry(name).or_default().push(ms);
                    }
                }
            }
        }

        let occ = gpu_r
            .read_gpu_occlusion_stats(&ctx.device, &ctx.queue)
            .expect("bench occlusion stats");
        let (c_wall_med, c_wall_p90) = median_and_p90(&cpu_wall_ms);
        let (g_wall_med, g_wall_p90) = median_and_p90(&gpu_wall_ms);
        let (c_gpu_med, c_gpu_p90) = median_and_p90(&cpu_totals);
        let (g_gpu_med, g_gpu_p90) = median_and_p90(&gpu_totals);
        let pct = if c_gpu_med > 1e-6 {
            (g_gpu_med - c_gpu_med) / c_gpu_med * 100.0
        } else {
            (g_wall_med - c_wall_med) / c_wall_med.max(1e-6) * 100.0
        };

        eprintln!("\n--- {name} ---");
        eprintln!(
            "  Occlusion: submitted_draws={} (early={}, late={}, culled={}), submitted_insts={} (early={}, late={}, culled={})",
            occ.submitted_draws,
            occ.early_visible_draws,
            occ.late_disoccluded_draws,
            occ.culled_draws,
            occ.submitted_instances,
            occ.early_visible_instances,
            occ.late_disoccluded_instances,
            occ.culled_instances,
        );
        eprintln!(
            "  GPU total: unculled med={c_gpu_med:.3} ms (p90={c_gpu_p90:.3} ms) -> stereo_hiz med={g_gpu_med:.3} ms (p90={g_gpu_p90:.3} ms) [{pct:+.1}%]"
        );
        eprintln!(
            "  Wall+poll: unculled med={c_wall_med:.3} ms (p90={c_wall_p90:.3} ms) -> stereo_hiz med={g_wall_med:.3} ms (p90={g_wall_p90:.3} ms)"
        );
        for (&pname, vals) in &cpu_passes {
            let (m, p) = median_and_p90(vals);
            eprintln!("    [unculled]   {pname:<22} med={m:.3} ms (p90={p:.3} ms)");
        }
        for (&pname, vals) in &gpu_passes {
            let (m, p) = median_and_p90(vals);
            eprintln!("    [stereo_hiz] {pname:<22} med={m:.3} ms (p90={p:.3} ms)");
        }
    }
}
