//! Block-compressed texture upload: compressed levels reach the GPU undecoded when the device
//! opts in to the matching feature, and every other case falls back to RGBA8 pixels that look the
//! same. Skips cleanly without a GPU, and per format family when the adapter lacks it.

use glam::Vec3;
use relic_core::{
    AmbientLight, CompressedFormat, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    StandardMaterial, Texture2D, TextureFilter,
};
use relic_image::decode_ktx2;
use relic_render::{
    BlitPass, GpuContext, GpuContextOptions, GpuTexture2D, GpuTextureDesc, MipGenerator,
    OffscreenTarget, RenderStats, Renderer, TEXTURE_COMPRESSION_FEATURES, TargetFormats,
    ViewportPool, supported_texture_compression, supports_compressed_format,
};

/// A `320 × 180` sRGB BC3 file with nine zstd-compressed mip levels.
const POSTER_KTX2: &[u8] =
    include_bytes!("../../relic-image/tests/fixtures/poster-bc3-mips-zstd.ktx2");
/// BC3 levels of a `22 × 14` image (not a multiple of the block size) and their decoded pixels.
const ODD_BC3_BLOCKS: &[u8] =
    include_bytes!("../../relic-image/tests/fixtures/bc3-22x14-mips.blocks");
const ODD_BC3_RGBA: &[u8] = include_bytes!("../../relic-image/tests/fixtures/bc3-22x14-mips.rgba");
/// Four ASTC `4 × 4` blocks forming an `8 × 8` image, and their decoded pixels.
const ASTC_BLOCKS: &[u8] = include_bytes!("../../relic-image/tests/fixtures/astc4x4-8x8.blocks");
const ASTC_RGBA: &[u8] = include_bytes!("../../relic-image/tests/fixtures/astc4x4-8x8.rgba");

fn plain_gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn compression_gpu() -> Option<GpuContext> {
    match GpuContext::headless_with_texture_compression() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn poster() -> Texture2D {
    decode_ktx2(POSTER_KTX2).expect("poster fixture")
}

/// Reads back one mip level by drawing it 1:1 into an RGBA8 target with the texture's color space.
fn read_level(gpu: &GpuContext, texture: &GpuTexture2D, level: u32) -> Vec<u8> {
    let (w, h) = texture.mip_size(level);
    let formats = TargetFormats {
        color: if texture.srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        samples: 1,
        ..TargetFormats::default()
    };
    let target = OffscreenTarget::new(&gpu.device, w, h, formats);
    let view = texture.texture().create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    });
    let mut blit = BlitPass::new(&gpu.device);
    blit.prepare(&gpu.device, formats.color);
    let source = blit.bind(&gpu.device, &view);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("compressed-test-readback"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.resolve_view(),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        assert!(blit.draw(
            &gpu.queue,
            &mut pass,
            &source,
            [0.0, 0.0, w as f32, h as f32],
            [w as f32, h as f32],
            formats.color,
            false,
        ));
    }
    gpu.queue.submit([encoder.finish()]);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

/// Largest difference over the color channels (the readback blends by alpha, so alpha is skipped).
fn max_rgb_difference(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len(), "pixel buffers differ in size");
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .flat_map(|(a, b)| (0..3).map(move |c| a[c].abs_diff(b[c])))
        .max()
        .unwrap_or(0)
}

#[test]
fn compression_features_are_opt_in_and_limited_to_what_the_adapter_offers() {
    let Some(plain) = plain_gpu() else { return };
    assert!(
        !plain
            .device
            .features()
            .intersects(TEXTURE_COMPRESSION_FEATURES),
        "the default context requests no optional features"
    );
    assert!(!supports_compressed_format(
        &plain.device,
        CompressedFormat::Bc7
    ));

    let Some(gpu) = compression_gpu() else { return };
    let offered = supported_texture_compression(&gpu.adapter);
    assert_eq!(
        gpu.device.features() & TEXTURE_COMPRESSION_FEATURES,
        offered
    );
    assert_eq!(
        supports_compressed_format(&gpu.device, CompressedFormat::Bc7),
        offered.contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    );
    let astc = CompressedFormat::astc(4, 4).expect("footprint");
    assert_eq!(
        supports_compressed_format(&gpu.device, astc),
        offered.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC)
    );
}

#[test]
fn bc_blocks_upload_undecoded_and_sample_like_the_software_decode() {
    let Some(gpu) = compression_gpu() else { return };
    if !supports_compressed_format(&gpu.device, CompressedFormat::Bc3) {
        eprintln!("skipping: adapter has no BC texture compression");
        return;
    }
    let texture = poster();
    assert_eq!(
        texture.compressed().map(|c| (c.format(), c.level_count())),
        Some((CompressedFormat::Bc3, 9))
    );

    let mips = MipGenerator::new();
    let uploaded = mips.upload(&gpu.device, &gpu.queue, "poster", &texture);
    assert_eq!(uploaded.compressed_format(), Some(CompressedFormat::Bc3));
    assert_eq!(uploaded.format(), wgpu::TextureFormat::Bc3RgbaUnormSrgb);
    assert_eq!(uploaded.mip_level_count(), 9);
    // The GPU's decoder and the software decoder agree on every level, including the ones
    // smaller than a block.
    for level in [0, 1, 4, 7, 8] {
        let gpu_pixels = read_level(&gpu, &uploaded, level);
        let cpu_pixels = texture.mip_level(level).expect("stored level");
        let worst = max_rgb_difference(&gpu_pixels, cpu_pixels);
        assert!(
            worst <= 3,
            "level {level}: GPU and software decode differ by {worst}"
        );
    }

    // RGBA8 writes and mip generation do not apply to compressed textures and must not raise
    // GPU validation errors.
    assert!(!uploaded.write_mip_level(&gpu.queue, 0, texture.rgba()));
    assert!(!uploaded.update_rgba8(&gpu.queue, texture.rgba()));
    mips.generate(&gpu.device, &gpu.queue, &uploaded);
    gpu.queue.submit([]);

    // Nearest-filtered textures keep a single level on either path.
    let nearest = texture.clone().with_filter(TextureFilter::Nearest);
    let uploaded = mips.upload(&gpu.device, &gpu.queue, "poster-nearest", &nearest);
    assert_eq!(uploaded.compressed_format(), Some(CompressedFormat::Bc3));
    assert_eq!(uploaded.mip_level_count(), 1);
}

#[test]
fn textures_fall_back_to_rgba8_whenever_blocks_cannot_be_used() {
    let texture = poster();
    let mips = MipGenerator::new();

    // A device without the feature: same levels, decoded pixels.
    if let Some(plain) = plain_gpu() {
        let uploaded = mips.upload(&plain.device, &plain.queue, "poster", &texture);
        assert_eq!(uploaded.compressed_format(), None);
        assert_eq!(uploaded.format(), wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(uploaded.mip_level_count(), 9);
        let level = read_level(&plain, &uploaded, 2);
        assert_eq!(
            max_rgb_difference(&level, texture.mip_level(2).expect("level")),
            0
        );
    }

    let Some(gpu) = compression_gpu() else { return };
    let mips = MipGenerator::new();

    // WebGPU requires compressed texture sizes to be a multiple of the block size.
    let odd_len = |level: u32| {
        let (w, h) = relic_core::mip_extent(22, 14, level);
        (
            CompressedFormat::Bc3.level_byte_len(w, h),
            (w * h * 4) as usize,
        )
    };
    let (mut blocks, mut pixels) = (Vec::new(), Vec::new());
    let (mut block_rest, mut pixel_rest) = (ODD_BC3_BLOCKS, ODD_BC3_RGBA);
    for level in 0..5 {
        let (block_len, pixel_len) = odd_len(level);
        blocks.push(block_rest[..block_len].to_vec());
        pixels.push(pixel_rest[..pixel_len].to_vec());
        (block_rest, pixel_rest) = (&block_rest[block_len..], &pixel_rest[pixel_len..]);
    }
    let odd = Texture2D::from_rgba8(22, 14, pixels[0].clone())
        .with_mip_levels(pixels[1..].to_vec())
        .try_with_compressed(CompressedFormat::Bc3, blocks)
        .expect("odd-sized chain");
    let uploaded = mips.upload(&gpu.device, &gpu.queue, "odd", &odd);
    assert_eq!(uploaded.compressed_format(), None);
    assert_eq!(uploaded.mip_level_count(), 5);

    // A file that asks for generated mipmaps has one compressed level; the RGBA8 path keeps the
    // full generated chain instead of dropping to that single level.
    let base_only = Texture2D::from_rgba8(320, 180, texture.rgba().to_vec())
        .try_with_compressed(
            CompressedFormat::Bc3,
            [texture
                .compressed()
                .and_then(|c| c.level(0))
                .expect("level 0")
                .to_vec()],
        )
        .expect("single level");
    assert!(base_only.generate_mipmaps());
    let uploaded = mips.upload(&gpu.device, &gpu.queue, "base-only", &base_only);
    assert_eq!(uploaded.compressed_format(), None);
    assert_eq!(uploaded.mip_level_count(), 9);
    // With generation turned off the single compressed level is all either path would hold.
    let single = base_only.with_generate_mipmaps(false);
    let uploaded = mips.upload(&gpu.device, &gpu.queue, "single", &single);
    assert_eq!(uploaded.mip_level_count(), 1);
    assert_eq!(
        uploaded.compressed_format().is_some(),
        supports_compressed_format(&gpu.device, CompressedFormat::Bc3)
    );

    // A rebuilt mip chain replaces the one the blocks hold, so the blocks are not used.
    let rebuilt = texture.clone().with_cpu_mipmaps();
    let uploaded = mips.upload(&gpu.device, &gpu.queue, "rebuilt", &rebuilt);
    assert_eq!(uploaded.compressed_format(), None);
    assert_eq!(uploaded.mip_level_count(), 9);

    // Dropping the blocks always selects RGBA8.
    let uploaded = mips.upload(
        &gpu.device,
        &gpu.queue,
        "dropped",
        &texture.without_compressed(),
    );
    assert_eq!(uploaded.compressed_format(), None);
}

/// One block of zeros as a single-level texture in `format`.
fn one_block(format: CompressedFormat, srgb: bool) -> Texture2D {
    let (w, h) = format.block_dimensions();
    Texture2D::from_rgba8(w, h, vec![0; (w * h * 4) as usize])
        .with_srgb(srgb)
        .with_generate_mipmaps(false)
        .try_with_compressed(format, [vec![0_u8; format.block_bytes()]])
        .expect("one block")
}

#[test]
fn every_block_format_uploads_as_its_own_gpu_format_and_color_space() {
    use wgpu::TextureFormat as F;
    use wgpu::{AstcBlock, AstcChannel};

    let Some(gpu) = compression_gpu() else { return };
    let mips = MipGenerator::new();
    let astc = |w, h| CompressedFormat::astc(w, h).expect("footprint");
    let cases = [
        (CompressedFormat::Bc1, false, F::Bc1RgbaUnorm),
        (CompressedFormat::Bc1, true, F::Bc1RgbaUnormSrgb),
        (CompressedFormat::Bc3, false, F::Bc3RgbaUnorm),
        (CompressedFormat::Bc3, true, F::Bc3RgbaUnormSrgb),
        (CompressedFormat::Bc4, false, F::Bc4RUnorm),
        (CompressedFormat::Bc5, false, F::Bc5RgUnorm),
        (CompressedFormat::Bc7, false, F::Bc7RgbaUnorm),
        (CompressedFormat::Bc7, true, F::Bc7RgbaUnormSrgb),
        (
            astc(4, 4),
            false,
            F::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Unorm,
            },
        ),
        (
            astc(8, 6),
            true,
            F::Astc {
                block: AstcBlock::B8x6,
                channel: AstcChannel::UnormSrgb,
            },
        ),
        (
            astc(12, 10),
            true,
            F::Astc {
                block: AstcBlock::B12x10,
                channel: AstcChannel::UnormSrgb,
            },
        ),
    ];
    for (format, srgb, expected) in cases {
        if !supports_compressed_format(&gpu.device, format) {
            eprintln!("skipping {format:?}: the adapter lacks its family");
            continue;
        }
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "block", &one_block(format, srgb));
        assert_eq!(uploaded.compressed_format(), Some(format), "{format:?}");
        assert_eq!(uploaded.format(), expected, "{format:?} srgb={srgb}");
    }

    // BC4 and BC5 have no sRGB variant. Sampling their blocks as linear would not match the
    // RGBA8 pixels of a texture flagged sRGB, so such a texture keeps the pixels.
    for format in [CompressedFormat::Bc4, CompressedFormat::Bc5] {
        let uploaded = mips.upload(&gpu.device, &gpu.queue, "srgb", &one_block(format, true));
        assert_eq!(uploaded.compressed_format(), None, "{format:?}");
        assert_eq!(uploaded.format(), F::Rgba8UnormSrgb, "{format:?}");
    }
    gpu.queue.submit([]);
}

#[test]
fn a_device_with_one_compression_family_keeps_the_other_familys_textures_decoded() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let options = wgpu::RequestAdapterOptions::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let bc = one_block(CompressedFormat::Bc3, true);
    let astc = one_block(CompressedFormat::astc(4, 4).expect("footprint"), true);
    for (feature, bc_kept, astc_kept) in [
        (wgpu::Features::TEXTURE_COMPRESSION_BC, true, false),
        (wgpu::Features::TEXTURE_COMPRESSION_ASTC, false, true),
    ] {
        if !adapter.features().contains(feature) {
            eprintln!("skipping {feature:?}: not offered by the adapter");
            continue;
        }
        let descriptor = wgpu::DeviceDescriptor {
            required_features: feature,
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&descriptor)) else {
            eprintln!("skipping {feature:?}: device request failed");
            continue;
        };
        let mips = MipGenerator::new();
        let uploaded = mips.upload(&device, &queue, "bc", &bc);
        assert_eq!(
            uploaded.compressed_format().is_some(),
            bc_kept,
            "{feature:?}"
        );
        let uploaded = mips.upload(&device, &queue, "astc", &astc);
        assert_eq!(
            uploaded.compressed_format().is_some(),
            astc_kept,
            "{feature:?}"
        );
        queue.submit([]);
    }
}

#[test]
fn compressed_levels_built_for_another_image_size_are_not_uploaded() {
    let Some(gpu) = compression_gpu() else { return };
    let format = [
        CompressedFormat::Bc3,
        CompressedFormat::astc(4, 4).expect("footprint"),
    ]
    .into_iter()
    .find(|format| supports_compressed_format(&gpu.device, *format));
    let Some(format) = format else {
        eprintln!("skipping: adapter has no texture compression");
        return;
    };
    // An 8 x 8 chain and a 16 x 4 chain both start with 64 bytes, then differ.
    let square = Texture2D::from_rgba8(8, 8, vec![0; 8 * 8 * 4])
        .try_with_compressed(
            format,
            [vec![0_u8; 64], vec![0; 16], vec![0; 16], vec![0; 16]],
        )
        .expect("8 x 8 chain");
    let wide = Texture2D::from_rgba8(16, 4, vec![0; 16 * 4 * 4])
        .try_with_compressed(
            format,
            [vec![0_u8; 64], vec![0; 32], vec![0; 16], vec![0; 16]],
        )
        .expect("16 x 4 chain");
    let upload = |width, height, texture: &Texture2D| {
        let desc = GpuTextureDesc::new(width, height, true).with_mip_level_count(4);
        let compressed = texture.compressed().expect("blocks");
        GpuTexture2D::from_compressed(&gpu.device, &gpu.queue, desc, compressed).is_some()
    };
    assert!(upload(8, 8, &square));
    assert!(upload(16, 4, &wide));
    assert!(!upload(16, 4, &square));
    assert!(!upload(8, 8, &wide));
    // Only the height differs.
    assert!(!upload(8, 4, &square));
    // Only the width differs.
    assert!(!upload(16, 8, &square));
    gpu.queue.submit([]);
}

#[test]
fn astc_blocks_upload_undecoded_and_sample_like_the_software_decode() {
    let Some(gpu) = compression_gpu() else { return };
    let astc = CompressedFormat::astc(4, 4).expect("footprint");
    if !supports_compressed_format(&gpu.device, astc) {
        eprintln!("skipping: adapter has no ASTC texture compression");
        return;
    }
    let texture = Texture2D::from_linear_rgba8(8, 8, ASTC_RGBA.to_vec())
        .with_generate_mipmaps(false)
        .try_with_compressed(astc, [ASTC_BLOCKS.to_vec()])
        .expect("astc level");
    let uploaded = MipGenerator::new().upload(&gpu.device, &gpu.queue, "astc", &texture);
    assert_eq!(uploaded.compressed_format(), Some(astc));
    assert!(matches!(
        uploaded.format(),
        wgpu::TextureFormat::Astc { .. }
    ));
    let worst = max_rgb_difference(&read_level(&gpu, &uploaded, 0), ASTC_RGBA);
    assert!(
        worst <= 2,
        "GPU ASTC decode differs from the expected pixels by {worst}"
    );
}

fn render_poster_panel(gpu: &GpuContext) -> Vec<u8> {
    let (width, height) = (320, 180);
    let mut scene = Scene::new()
        .with_background(0x101010)
        .with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let id = scene.add_texture(poster().with_anisotropy(4));
    scene.add(
        Mesh::new(
            PlaneGeometry::new(16.0, 9.0),
            StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0).with_map(id),
        )
        .with_position(Vec3::new(0.0, -1.0, -4.0)),
    );
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, width, height, formats);
    let camera = PerspectiveCamera::new(0.9, width as f32 / height as f32, 0.1, 100.0)
        .look_at(Vec3::new(0.0, 1.5, 6.0), Vec3::new(0.0, -1.0, -4.0))
        .into_camera();
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    target.read_rgba(&gpu.device, &gpu.queue).expect("readback")
}

#[test]
fn a_scene_renders_the_same_with_compressed_and_decoded_textures() {
    let (Some(plain), Some(compressed)) = (plain_gpu(), compression_gpu()) else {
        return;
    };
    let decoded_frame = render_poster_panel(&plain);
    let compressed_frame = render_poster_panel(&compressed);
    assert_eq!(decoded_frame.len(), compressed_frame.len());
    let total: u64 = decoded_frame
        .iter()
        .zip(&compressed_frame)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    let mean = total as f64 / decoded_frame.len() as f64;
    assert!(
        mean < 0.5,
        "frames differ by {mean:.3} per channel on average"
    );
    // The floor panel is actually textured, not a flat fallback color.
    let lumas: Vec<u32> = compressed_frame
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]))
        .collect();
    assert!(lumas.iter().max() > lumas.iter().min().map(|m| m + 200).as_ref());
}

fn context_with(options: GpuContextOptions) -> Option<GpuContext> {
    match GpuContext::headless_with(options) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

#[test]
fn compute_limits_and_texture_compression_combine_on_one_device() {
    let options = GpuContextOptions::new()
        .with_compute(true)
        .with_texture_compression(true);
    let Some(gpu) = context_with(options) else {
        return;
    };
    // Compression: exactly the families the adapter offers, as when it is requested alone.
    assert_eq!(
        gpu.device.features(),
        supported_texture_compression(&gpu.adapter)
    );
    // Compute: baseline WebGPU limits, above the downlevel ones the default context gets.
    let baseline = wgpu::Limits::default();
    let limits = gpu.device.limits();
    assert!(
        limits.max_storage_buffers_per_shader_stage
            >= baseline.max_storage_buffers_per_shader_stage
    );
    assert!(
        limits.max_compute_workgroups_per_dimension
            >= baseline.max_compute_workgroups_per_dimension
    );
    assert!(limits.max_bind_groups >= baseline.max_bind_groups);
    #[cfg(feature = "compute")]
    assert!(relic_render::supports_compute(&gpu.device));
}

#[test]
fn each_context_option_changes_only_what_it_names() {
    let Some(plain) = context_with(GpuContextOptions::default()) else {
        return;
    };
    let downlevel = wgpu::Limits::downlevel_defaults();
    let storage_buffers =
        |gpu: &GpuContext| gpu.device.limits().max_storage_buffers_per_shader_stage;
    // No options is the portable baseline `GpuContext::headless()` promises.
    assert_eq!(plain.device.features(), wgpu::Features::empty());
    assert_eq!(
        storage_buffers(&plain),
        downlevel.max_storage_buffers_per_shader_stage
    );
    let Some(headless) = plain_gpu() else { return };
    assert_eq!(headless.device.features(), wgpu::Features::empty());
    assert_eq!(headless.device.limits(), plain.device.limits());

    // Compute raises limits and requests no feature.
    let Some(compute) = context_with(GpuContextOptions::new().with_compute(true)) else {
        return;
    };
    assert_eq!(compute.device.features(), wgpu::Features::empty());
    assert!(storage_buffers(&compute) > storage_buffers(&plain));

    // The compute shorthand is the compute option and nothing else.
    #[cfg(feature = "compute")]
    if let Ok(shorthand) = GpuContext::headless_compute() {
        assert_eq!(shorthand.device.features(), wgpu::Features::empty());
        assert_eq!(shorthand.device.limits(), compute.device.limits());
    }

    // Texture compression adds features and leaves the limits alone.
    let Some(compressed) = compression_gpu() else {
        return;
    };
    assert_eq!(compressed.device.limits(), plain.device.limits());
    assert_eq!(
        compressed.device.features(),
        supported_texture_compression(&compressed.adapter)
    );
}

/// Bytes of the poster's nine levels as BC3 blocks (16 bytes per `4 × 4` block) and as RGBA8.
const POSTER_BC3_BYTES: u64 = 4845 * 16;
const POSTER_RGBA8_BYTES: u64 = 76_763 * 4;
/// Bytes of the single-level `4 × 4` RGBA8 texture drawn next to the poster.
const SWATCH_BYTES: u64 = 4 * 4 * 4;

/// The poster (which carries BC3 levels) next to a plain RGBA8 texture, and a camera on both.
fn mixed_scene() -> (Scene, relic_core::Camera) {
    let mut scene = Scene::new().with_ambient_light(AmbientLight::new(0xffffff, 1.0));
    let swatch =
        Texture2D::checkerboard(4, 2, 0xffffff, 0x202020).with_filter(TextureFilter::Nearest);
    for (x, texture) in [(-1.0, poster()), (1.0, swatch)] {
        let id = scene.add_texture(texture);
        scene.add(
            Mesh::new(
                PlaneGeometry::new(1.5, 1.5),
                StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0).with_map(id),
            )
            .with_position(Vec3::new(x, 0.0, 0.0)),
        );
    }
    let camera = PerspectiveCamera::new(0.9, 1.0, 0.1, 100.0)
        .look_at(Vec3::new(0.0, 4.0, 4.0), Vec3::ZERO)
        .into_camera();
    (scene, camera)
}

fn stats_of_a_mixed_scene(gpu: &GpuContext) -> RenderStats {
    let (scene, camera) = mixed_scene();
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 64, 64, formats);
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    renderer.stats()
}

#[test]
fn render_stats_count_compressed_textures_and_the_memory_they_save() {
    // Without the opt-in both textures are RGBA8.
    if let Some(plain) = plain_gpu() {
        let stats = stats_of_a_mixed_scene(&plain);
        assert_eq!(stats.cached_textures, 2);
        assert_eq!(stats.compressed_textures, 0);
        assert_eq!(stats.texture_bytes, POSTER_RGBA8_BYTES + SWATCH_BYTES);
    }

    let Some(gpu) = compression_gpu() else { return };
    let stats = stats_of_a_mixed_scene(&gpu);
    assert_eq!(stats.cached_textures, 2);
    if supports_compressed_format(&gpu.device, CompressedFormat::Bc3) {
        // Only the poster has blocks; the RGBA8 texture beside it is not counted.
        assert_eq!(stats.compressed_textures, 1);
        assert_eq!(stats.texture_bytes, POSTER_BC3_BYTES + SWATCH_BYTES);
    } else {
        eprintln!("adapter has no BC texture compression: expecting the RGBA8 fallback");
        assert_eq!(stats.compressed_textures, 0);
        assert_eq!(stats.texture_bytes, POSTER_RGBA8_BYTES + SWATCH_BYTES);
    }
}

#[test]
fn a_viewport_pool_totals_texture_memory_over_the_slots_it_drew() {
    let Some(gpu) = compression_gpu() else { return };
    let (scene, camera) = mixed_scene();
    let mut pool = ViewportPool::new();
    pool.begin_frame();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for slot in [1, 2] {
        pool.encode_slot(
            slot,
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &scene,
            &camera,
            (64, 64),
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
    }
    gpu.queue.submit([encoder.finish()]);

    // Each slot owns a renderer with its own texture cache, so the pool holds both copies.
    let one = pool.slot_stats(1).expect("slot 1");
    assert_eq!(one.cached_textures, 2);
    assert!(one.texture_bytes > 0);
    let total = pool.total_stats();
    assert_eq!(total.cached_textures, 4);
    assert_eq!(total.texture_bytes, 2 * one.texture_bytes);
    assert_eq!(total.compressed_textures, 2 * one.compressed_textures);
    if supports_compressed_format(&gpu.device, CompressedFormat::Bc3) {
        assert_eq!(total.compressed_textures, 2);
    }
}

#[test]
fn byte_size_counts_blocks_along_each_axis_of_a_non_square_footprint() {
    let Some(gpu) = compression_gpu() else { return };
    let astc = CompressedFormat::astc(8, 6).expect("footprint");
    if !supports_compressed_format(&gpu.device, astc) {
        eprintln!("skipping: adapter has no ASTC texture compression");
        return;
    }
    // 16 x 24 texels in 8 x 6 blocks: two across, four down, 16 bytes each.
    let blocks = vec![0_u8; 2 * 4 * astc.block_bytes()];
    let texture = Texture2D::from_linear_rgba8(16, 24, vec![0; 16 * 24 * 4])
        .with_generate_mipmaps(false)
        .try_with_compressed(astc, [blocks])
        .expect("astc level");
    let uploaded = MipGenerator::new().upload(&gpu.device, &gpu.queue, "astc-8x6", &texture);
    assert_eq!(uploaded.compressed_format(), Some(astc));
    assert_eq!(uploaded.byte_size(), 2 * 4 * 16);
}
