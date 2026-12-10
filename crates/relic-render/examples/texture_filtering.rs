//! Headless comparison of texture minification filters on a checkerboard floor seen at a grazing
//! angle (`texture_filtering`).
//!
//! Renders three rows into one PNG, top to bottom:
//!
//! 1. a single mip level (`Texture2D::with_generate_mipmaps(false)`): distant cells alias into
//!    Moiré patterns;
//! 2. the default upload with a generated mip chain and trilinear filtering: alias-free, but the
//!    floor blurs toward the horizon;
//! 3. the mip chain plus `16×` anisotropic filtering (`Texture2D::with_anisotropy(16)`): alias-free
//!    and sharp at grazing angles.
//!
//! ```bash
//! cargo run -p relic-render --example texture_filtering --release -- --out target/texture-filtering.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};

use glam::Vec3;
use relic_core::{
    AmbientLight, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    StandardMaterial, Texture2D,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const ROW_WIDTH: u32 = 960;
const ROW_HEIGHT: u32 = 300;
/// Height in pixels of the dark separator between rows.
const GAP: u32 = 6;

fn floor_scene(checker: Texture2D) -> Scene {
    let mut scene = Scene::new()
        .with_background(0x0b0d12)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.55))
        .with_directional_light(DirectionalLight::new(Vec3::new(0.3, 1.0, 0.4), 0.6));
    let id = scene.add_texture(checker);
    scene.add(Mesh::new(
        PlaneGeometry::new(120.0, 120.0),
        StandardMaterial::new([1.0, 1.0, 1.0], 0.0, 1.0)
            .with_map(id)
            .with_uv_scale(40.0, 40.0),
    ));
    scene
}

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
    let mut out = PathBuf::from("target/texture-filtering.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("texture_filtering [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, ROW_WIDTH, ROW_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.8, ROW_WIDTH as f32 / ROW_HEIGHT as f32, 0.1, 400.0)
        .look_at(Vec3::new(0.0, 1.4, 8.0), Vec3::new(0.0, -0.7, 0.0))
        .into_camera();

    let checker = || Texture2D::checkerboard(256, 8, 0xf2efe6, 0x1b2330);
    let rows = [
        checker().with_generate_mipmaps(false),
        checker(),
        checker().with_anisotropy(16),
    ];

    let height = ROW_HEIGHT * rows.len() as u32 + GAP * (rows.len() as u32 - 1);
    let mut image = vec![0_u8; (ROW_WIDTH * height * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (row, texture) in rows.into_iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        let scene = floor_scene(texture);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let start = (row as u32 * (ROW_HEIGHT + GAP) * ROW_WIDTH * 4) as usize;
        image[start..start + rgba.len()].copy_from_slice(&rgba);
    }

    write_png(&out, ROW_WIDTH, height, &image)?;
    println!("wrote {} ({ROW_WIDTH}x{height})", out.display());
    Ok(())
}
