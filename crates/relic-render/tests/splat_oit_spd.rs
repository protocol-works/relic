//! Metal / WebGPU regression tests for:
//! 1. Order-independent & hybrid transparency (`SplatTransparencyMode::WeightedOit` / `Hybrid`)
//!    in `SplatPass` — verifying zero per-frame sorting, exact draw-order invariance, smooth
//!    camera-orbit transitions with zero depth-sort popping, and opaque depth occlusion.
//! 2. Compute Single-Pass Downsampler (SPD) mipmap generation (`MipGenerator`) — verifying
//!    `Rgba8Unorm` and `Rgba16Float` SPD mips match fragment mipgen within 1 LSB across
//!    power-of-two, rectangular, 1D-strip, and odd-sized textures, and fall back cleanly when
//!    `compute` or `STORAGE_BINDING` is absent.

use glam::{Quat, Vec3};
use relic_core::{
    BoxGeometry, GaussianSplat, GaussianSplatCloud, Mesh, PerspectiveCamera, Scene,
    SplatTransparencyMode, StandardMaterial, full_mip_level_count, mip_extent,
};
use relic_render::{
    GpuContext, MipGenerator, OffscreenTarget, Renderer, SplatPass, SplatSort, TargetFormats, wgpu,
};

const W: u32 = 128;
const H: u32 = 96;

fn gpu_context() -> Option<GpuContext> {
    #[cfg(feature = "compute")]
    {
        GpuContext::headless_compute()
            .or_else(|_| GpuContext::headless())
            .ok()
    }
    #[cfg(not(feature = "compute"))]
    {
        GpuContext::headless().ok()
    }
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * W + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn render_oit(
    gpu: &GpuContext,
    pass: &SplatPass,
    target: &OffscreenTarget,
    oit: &relic_render::SplatOitTargets,
    mesh: &mut relic_render::SplatMesh,
    camera: &relic_core::Camera,
) -> (SplatSort, Vec<u8>) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let sort = pass.prepare(&gpu.queue, &mut encoder, mesh, camera, [W as f32, H as f32]);
    {
        // Clear target (preserving MSAA color when samples > 1 so `encode_oit_to_target` loads it).
        let _clear = target.begin_with_msaa_store(&mut encoder, wgpu::Color::TRANSPARENT, true);
    }
    pass.encode_oit_to_target(&mut encoder, target, oit, &[mesh]);
    gpu.queue.submit([encoder.finish()]);
    (
        sort,
        target.read_rgba(&gpu.device, &gpu.queue).expect("readback"),
    )
}

#[test]
fn oit_skips_sorting_and_matches_single_splat_exact() {
    let Some(gpu) = gpu_context() else {
        return;
    };
    let splat = GaussianSplat::new(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.35, 0.2, 0.1),
        Quat::from_rotation_z(0.4),
    )
    .with_color([0.9, 0.35, 0.15])
    .with_opacity(0.8);
    let camera = PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO);

    for samples in [1, 4] {
        let formats = TargetFormats {
            samples,
            ..TargetFormats::default()
        };
        let target = OffscreenTarget::new(&gpu.device, W, H, formats);
        let pass = SplatPass::new(&gpu.device, formats);
        let oit = pass.create_oit_targets(&gpu.device, W, H);

        // Reference sorted render.
        let sorted_cloud = GaussianSplatCloud::from_splats(vec![splat]);
        let mut sorted_mesh = pass.upload(&gpu.device, &gpu.queue, &sorted_cloud).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let sort_ref = pass.prepare(
            &gpu.queue,
            &mut encoder,
            &mut sorted_mesh,
            &camera,
            [W as f32, H as f32],
        );
        assert_ne!(sort_ref, SplatSort::Skipped);
        {
            let mut frame = target.begin(&mut encoder, wgpu::Color::TRANSPARENT);
            pass.draw(&mut frame, &sorted_mesh);
        }
        gpu.queue.submit([encoder.finish()]);
        let expected = target.read_rgba(&gpu.device, &gpu.queue).unwrap();

        for mode in [
            SplatTransparencyMode::WeightedOit,
            SplatTransparencyMode::Hybrid,
        ] {
            let cloud = GaussianSplatCloud::from_splats(vec![splat]).with_transparency_mode(mode);
            let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();
            assert_eq!(mesh.transparency_mode(), mode);

            let (sort, actual) = render_oit(&gpu, &pass, &target, &oit, &mut mesh, &camera);
            assert_eq!(
                sort,
                SplatSort::Skipped,
                "mode {mode:?} must skip CPU/GPU sorting"
            );

            // For a single splat, OIT resolves to exact premultiplied alpha blending.
            let diff = max_abs_diff(&actual, &expected);
            assert!(
                diff <= 2,
                "single-splat {mode:?} (samples={samples}) differed from sorted by {diff} LSB"
            );
        }
    }
}

#[test]
fn oit_is_order_independent_and_has_zero_camera_angle_popping() {
    let Some(gpu) = gpu_context() else {
        return;
    };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let pass = SplatPass::new(&gpu.device, formats);
    let oit = pass.create_oit_targets(&gpu.device, W, H);

    let splats = vec![
        GaussianSplat::new(
            Vec3::new(-0.08, 0.0, 0.05),
            Vec3::new(0.4, 0.35, 0.12),
            Quat::IDENTITY,
        )
        .with_color([1.0, 0.1, 0.1])
        .with_opacity(0.75),
        GaussianSplat::new(
            Vec3::new(0.08, 0.0, -0.05),
            Vec3::new(0.4, 0.35, 0.12),
            Quat::IDENTITY,
        )
        .with_color([0.1, 0.3, 1.0])
        .with_opacity(0.75),
        GaussianSplat::new(
            Vec3::new(0.0, 0.06, 0.0),
            Vec3::new(0.35, 0.35, 0.12),
            Quat::IDENTITY,
        )
        .with_color([0.1, 0.9, 0.2])
        .with_opacity(0.6),
    ];
    let mut reversed = splats.clone();
    reversed.reverse();

    let cam_front = PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO);

    for mode in [
        SplatTransparencyMode::WeightedOit,
        SplatTransparencyMode::Hybrid,
    ] {
        let mut mesh_a = pass
            .upload(
                &gpu.device,
                &gpu.queue,
                &GaussianSplatCloud::from_splats(splats.clone()).with_transparency_mode(mode),
            )
            .unwrap();
        let mut mesh_b = pass
            .upload(
                &gpu.device,
                &gpu.queue,
                &GaussianSplatCloud::from_splats(reversed.clone()).with_transparency_mode(mode),
            )
            .unwrap();

        let (sort_a, img_a) = render_oit(&gpu, &pass, &target, &oit, &mut mesh_a, &cam_front);
        let (sort_b, img_b) = render_oit(&gpu, &pass, &target, &oit, &mut mesh_b, &cam_front);
        assert_eq!(sort_a, SplatSort::Skipped);
        assert_eq!(sort_b, SplatSort::Skipped);
        let order_diff = max_abs_diff(&img_a, &img_b);
        assert!(
            order_diff <= 1,
            "{mode:?} must be draw-order invariant, got max diff {order_diff}"
        );

        // Orbit smoothly across the plane where the red and blue splats cross in depth.
        // In sorted mode, the discrete flip causes a sudden color pop at the crossing angle;
        // in OIT/Hybrid mode, the center pixel transitions smoothly with zero popping.
        let mut prev_center: Option<[u8; 4]> = None;
        let mut max_step_jump = 0u8;
        for step in -10..=10 {
            let angle = (step as f32) * 0.035; // ~2 degrees per step
            let eye = Vec3::new(3.0 * angle.sin(), 0.0, 3.0 * angle.cos());
            let cam = PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 40.0)
                .look_at(eye, Vec3::ZERO);
            let (sort, img) = render_oit(&gpu, &pass, &target, &oit, &mut mesh_a, &cam);
            assert_eq!(sort, SplatSort::Skipped);
            let c = pixel(&img, W / 2, H / 2);
            if let Some(p) = prev_center {
                let jump = c
                    .iter()
                    .zip(p.iter())
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                max_step_jump = max_step_jump.max(jump);
            }
            prev_center = Some(c);
        }
        assert!(
            max_step_jump <= 12,
            "{mode:?} exhibited camera-angle popping: max 2-deg step jump = {max_step_jump} LSB"
        );
    }

    // Verify Hybrid mode gives stronger foreground occlusion than WeightedOit when depth-separated.
    let separated = vec![
        GaussianSplat::new(Vec3::new(0.0, 0.0, 0.8), Vec3::splat(0.35), Quat::IDENTITY)
            .with_color([1.0, 0.0, 0.0])
            .with_opacity(0.95),
        GaussianSplat::new(Vec3::new(0.0, 0.0, -0.8), Vec3::splat(0.35), Quat::IDENTITY)
            .with_color([0.0, 0.0, 1.0])
            .with_opacity(0.95),
    ];
    let mut hybrid_mesh = pass
        .upload(
            &gpu.device,
            &gpu.queue,
            &GaussianSplatCloud::from_splats(separated)
                .with_transparency_mode(SplatTransparencyMode::Hybrid),
        )
        .unwrap();
    let (_, hybrid_img) = render_oit(&gpu, &pass, &target, &oit, &mut hybrid_mesh, &cam_front);
    let center = pixel(&hybrid_img, W / 2, H / 2);
    assert!(
        center[0] > 200 && center[2] < 80,
        "Hybrid OIT should strongly favor the near red splat over the far blue splat, got {center:?}"
    );
}

#[test]
fn oit_depth_tests_against_opaque_geometry() {
    let Some(gpu) = gpu_context() else {
        return;
    };
    let formats = TargetFormats {
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, W, H, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    let pass = SplatPass::new(&gpu.device, formats);
    let oit = pass.create_oit_targets(&gpu.device, W, H);

    let mut scene = Scene::new().with_background(0x000000);
    scene.add_mesh(Mesh::new(
        BoxGeometry::new(2.0, 2.0, 0.2),
        StandardMaterial::obsidian(),
    ));

    let camera = PerspectiveCamera::new(0.8, W as f32 / H as f32, 0.1, 40.0)
        .look_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO);

    // One bright red splat in front of the wall (z = +1.0) on the left,
    // and one bright green splat behind the wall (z = -1.0) on the right.
    let cloud = GaussianSplatCloud::from_splats(vec![
        GaussianSplat::new(Vec3::new(-0.5, 0.0, 1.0), Vec3::splat(0.25), Quat::IDENTITY)
            .with_color([1.0, 0.0, 0.0])
            .with_opacity(0.95),
        GaussianSplat::new(Vec3::new(0.5, 0.0, -1.0), Vec3::splat(0.25), Quat::IDENTITY)
            .with_color([0.0, 1.0, 0.0])
            .with_opacity(0.95),
    ])
    .with_transparency_mode(SplatTransparencyMode::Hybrid);
    let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud).unwrap();

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.encode_into(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &scene,
        &camera,
        &target,
    );
    let sort = pass.prepare(
        &gpu.queue,
        &mut encoder,
        &mut mesh,
        &camera,
        [W as f32, H as f32],
    );
    assert_eq!(sort, SplatSort::Skipped);
    pass.encode_oit_to_target(&mut encoder, &target, &oit, &[&mesh]);
    gpu.queue.submit([encoder.finish()]);

    let rgba = target.read_rgba(&gpu.device, &gpu.queue).unwrap();
    let left_red = pixel(&rgba, W / 3, H / 2);
    let right_occluded = pixel(&rgba, (W * 2) / 3, H / 2);
    let rgba_ref = &rgba;
    let max_red_px = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y, pixel(rgba_ref, x, y))))
        .max_by_key(|(_, _, p)| p[0].saturating_sub(p[1].max(p[2])))
        .unwrap_or((0, 0, [0; 4]));
    assert!(
        left_red[0] > 180,
        "front splat should be visible over opaque box, got {left_red:?} (right={right_occluded:?}, max_red_px={max_red_px:?})"
    );
    assert!(
        right_occluded[1].abs_diff(right_occluded[0]) <= 2,
        "back green splat should be occluded by opaque obsidian box depth buffer, got {right_occluded:?}"
    );
}

// -------------------------------------------------------------------------------------------------
// Compute SPD Mipmap Generator tests
// -------------------------------------------------------------------------------------------------

fn deterministic_rgba8(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..width * height * 4)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

fn read_mip_raw(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    level: u32,
    bytes_per_pixel: u32,
) -> Vec<u8> {
    let (w, h) = mip_extent(texture.width(), texture.height(), level);
    let unpadded = w * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let size = u64::from(padded) * u64::from(h);
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spd-test-readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).expect("send map result");
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    rx.recv().expect("map channel").expect("buffer map");
    let mapped = slice.get_mapped_range().expect("mapped range");
    let mut out = Vec::with_capacity((unpadded * h) as usize);
    for row in 0..h {
        let start = (row * padded) as usize;
        out.extend_from_slice(&mapped[start..start + unpadded as usize]);
    }
    drop(mapped);
    staging.unmap();
    out
}

#[test]
fn spd_mipgen_matches_fragment_mipgen_rgba8_and_rgba16f() {
    let Some(gpu) = gpu_context() else {
        return;
    };
    let mips = MipGenerator::new();
    #[cfg(feature = "compute")]
    assert!(
        mips.supports_spd(&gpu.device),
        "compute-enabled headless Metal/WebGPU device should support SPD mipgen"
    );

    // 1. Rgba8Unorm across square POT, rectangular POT, 1D strip, and mixed even/odd sizes.
    for (seed, (width, height)) in (1u32..).zip([(64, 64), (128, 32), (16, 1), (20, 12)]) {
        let level_count = full_mip_level_count(width, height);
        let pixels = deterministic_rgba8(width, height, seed);

        let make_tex = |storage: bool| {
            let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT;
            if storage {
                usage |= wgpu::TextureUsages::STORAGE_BINDING;
            }
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spd-test-rgba8"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage,
                view_formats: &[],
            });
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            tex
        };

        let spd_tex = make_tex(mips.supports_spd(&gpu.device));
        let frag_tex = make_tex(false);

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        mips.encode_mips_for_format(
            &gpu.device,
            &mut encoder,
            &spd_tex,
            wgpu::TextureFormat::Rgba8Unorm,
            level_count,
        );
        mips.encode_mips_fragment(
            &gpu.device,
            &mut encoder,
            &frag_tex,
            wgpu::TextureFormat::Rgba8Unorm,
            level_count,
        );
        gpu.queue.submit([encoder.finish()]);

        for level in 1..level_count {
            let a = read_mip_raw(&gpu, &spd_tex, level, 4);
            let b = read_mip_raw(&gpu, &frag_tex, level, 4);
            let diff = max_abs_diff(&a, &b);
            assert!(
                diff <= 1,
                "Rgba8Unorm {width}x{height} mip {level}: SPD vs fragment max diff = {diff} LSB"
            );
        }
    }

    // 2. Rgba16Float HDR textures (64x64 and 128x64, covering multiple SPD batches).
    for (seed, (width, height)) in (10u32..).zip([(64, 64), (128, 64)]) {
        let level_count = full_mip_level_count(width, height);
        let noise = deterministic_rgba8(width, height, seed);
        let half_pixels: Vec<u16> = noise
            .iter()
            .map(|&b| f32_to_f16_bits(f32::from(b) / 64.0)) // 0.0..~4.0 HDR range
            .collect();

        let make_hdr = |storage: bool| {
            let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT;
            if storage {
                usage |= wgpu::TextureUsages::STORAGE_BINDING;
            }
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spd-test-rgba16f"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage,
                view_formats: &[],
            });
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&half_pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 8),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            tex
        };

        let spd_tex = make_hdr(mips.supports_spd(&gpu.device));
        let frag_tex = make_hdr(false);

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        mips.encode_mips_for_format(
            &gpu.device,
            &mut encoder,
            &spd_tex,
            wgpu::TextureFormat::Rgba16Float,
            level_count,
        );
        mips.encode_mips_fragment(
            &gpu.device,
            &mut encoder,
            &frag_tex,
            wgpu::TextureFormat::Rgba16Float,
            level_count,
        );
        gpu.queue.submit([encoder.finish()]);

        for level in 1..level_count {
            let a_raw = read_mip_raw(&gpu, &spd_tex, level, 8);
            let b_raw = read_mip_raw(&gpu, &frag_tex, level, 8);
            let a_u16: &[u16] = bytemuck::cast_slice(&a_raw);
            let b_u16: &[u16] = bytemuck::cast_slice(&b_raw);
            let max_err = a_u16
                .iter()
                .zip(b_u16)
                .map(|(&x, &y)| (f16_bits_to_f32(x) - f16_bits_to_f32(y)).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= 2e-3,
                "Rgba16Float {width}x{height} mip {level}: SPD vs fragment max err = {max_err}"
            );
        }
    }
}
