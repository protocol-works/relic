//! Headless render of three panels textured from encoded image files decoded by `relic-image`
//! (`image_textures`): a PNG, a progressive JPEG, and a KTX2 file (BC3 blocks, zstd-compressed,
//! with its own mip chain).
//!
//! The device opts in to texture compression, so on GPUs with BC support the KTX2 panel samples
//! the file's blocks directly instead of decoded pixels. Pass `--decoded` to force RGBA8.
//!
//! ```bash
//! cargo run -p relic-render --example image_textures --release -- --decoded --out target/decoded.png
//! cargo run -p relic-render --example image_textures --release -- --out target/compressed.png
//! ```
//!
//! `demo/image-textures.png` is the `--decoded` frame. `demo/compressed-texture-upload.png` is
//! the compressed frame stacked on top of the `--decoded` frame; the two differ by at most
//! 2/255.

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    StandardMaterial, Texture2D,
};
use relic_image::Texture2DImageExt;
use relic_render::{
    GpuContext, GpuContextOptions, MipGenerator, OffscreenTarget, Renderer, TargetFormats,
};

const POSTER_PNG: &[u8] = include_bytes!("../../../demo/relic-poster.png");
const POSTER_JPEG: &[u8] =
    include_bytes!("../../relic-image/tests/fixtures/poster-progressive.jpg");
const POSTER_KTX2: &[u8] =
    include_bytes!("../../relic-image/tests/fixtures/poster-bc3-mips-zstd.ktx2");

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 380;

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut out = PathBuf::from("target/image-textures.png");
    let mut decoded = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "--decoded" => decoded = true,
            "-h" | "--help" => {
                println!("image_textures [--out PATH] [--decoded]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let png = Texture2D::from_png_bytes(POSTER_PNG)?;
    let jpeg = Texture2D::from_jpeg_bytes(POSTER_JPEG)?;
    let ktx2 = Texture2D::from_ktx2_bytes(POSTER_KTX2)?;
    let ktx2_probe = ktx2.clone();
    println!(
        "decoded PNG {}x{}, JPEG {}x{}, and KTX2 {}x{} with {} mip levels",
        png.width(),
        png.height(),
        jpeg.width(),
        jpeg.height(),
        ktx2.width(),
        ktx2.height(),
        ktx2.mip_level_count()
    );

    let mut scene = Scene::new()
        .with_background(0x0b0d12)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.9))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.2, 0.5, 1.0), 0.4));
    for (texture, x, yaw) in [(png, -2.5, 0.22_f32), (jpeg, 0.0, 0.0), (ktx2, 2.5, -0.22)] {
        let aspect = texture.width() as f32 / texture.height() as f32;
        let id = scene.add_texture(texture.with_anisotropy(8));
        scene.add(
            Mesh::new(
                PlaneGeometry::new(1.3 * aspect, 1.3),
                // An upright plane has `v = 0` along its bottom edge; image row 0 is the top.
                StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 0.9)
                    .with_map(id)
                    .with_uv_scale(1.0, -1.0),
            )
            .with_position(Vec3::new(x, 0.0, 0.0))
            .with_rotation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(FRAC_PI_2)),
        );
    }

    let gpu =
        GpuContext::headless_with(GpuContextOptions::new().with_texture_compression(!decoded))?;
    let probe = MipGenerator::new().upload(&gpu.device, &gpu.queue, "probe", &ktx2_probe);
    println!(
        "KTX2 panel uploads as {:?} ({} mip levels)",
        probe.format(),
        probe.mip_level_count()
    );
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.5, WIDTH as f32 / HEIGHT as f32, 0.1, 50.0)
        .look_at(Vec3::new(0.0, 0.0, 5.2), Vec3::ZERO)
        .into_camera();
    let mut renderer = Renderer::new(&gpu.device, formats);
    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let stats = renderer.stats();
    println!(
        "{} of {} textures compressed, {} bytes of texture memory",
        stats.compressed_textures, stats.cached_textures, stats.texture_bytes
    );
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;

    write_png(&out, WIDTH, HEIGHT, &rgba)?;
    println!("wrote {} ({WIDTH}x{HEIGHT})", out.display());
    Ok(())
}
