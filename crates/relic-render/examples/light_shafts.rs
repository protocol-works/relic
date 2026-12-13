//! Headless comparison of a hall with and without volumetric light shafts (`light_shafts`).
//!
//! Renders the same hall three times into one PNG, top to bottom. Low sunlight enters between
//! the pillars of one wall:
//!
//! 1. with light shafts off;
//! 2. with light shafts on: the sun's shadow maps carve the haze into one beam per gap;
//! 3. with light shafts on and the sun's shadow off: no shadow map, so no shafts.
//!
//! ```bash
//! cargo run -p relic-render --example light_shafts --release -- --out target/light_shafts.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};

use glam::Vec3;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    SphereGeometry, StandardMaterial,
};
use relic_render::{
    EffectComposer, GpuContext, LightShaftConfig, OffscreenTarget, PostProcessConfig, Renderer,
    TargetFormats,
};

const ROW_WIDTH: u32 = 960;
const ROW_HEIGHT: u32 = 400;
/// Height in pixels of the dark separator between rows.
const GAP: u32 = 6;
const BACKGROUND: u32 = 0x05070b;

/// Half the hall's side, its ceiling height, and the wall thickness.
const HALF: f32 = 7.0;
const HEIGHT: f32 = 4.5;
const WALL: f32 = 0.3;

/// A closed hall whose `-X` wall is a row of pillars, with the sun low behind them.
fn hall(sun_casts_shadow: bool) -> Scene {
    let stone = StandardMaterial::dielectric_hex(0x8d8a84, 0.85);
    let mut scene = Scene::new()
        .with_background(BACKGROUND)
        .with_ambient_light(AmbientLight::new(0xa8b8d8, 0.12))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-1.0, 0.75, 0.25), 3.2)
                .with_color_hex(0xffe2b0)
                .with_csm(3, 30.0)
                .with_cast_shadow(sun_casts_shadow),
        );
    scene.add_mesh(Mesh::new(
        PlaneGeometry::new(HALF * 2.0, HALF * 2.0),
        StandardMaterial::dielectric_hex(0x6f6a62, 0.7),
    ));
    let mut slab = |size: Vec3, center: Vec3| {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(size.x, size.y, size.z), stone)
                .with_xyz(center.x, center.y, center.z),
        );
    };
    let span = HALF * 2.0 + WALL;
    slab(
        Vec3::new(span, WALL, span),
        Vec3::new(0.0, HEIGHT + WALL * 0.5, 0.0),
    );
    slab(
        Vec3::new(span, HEIGHT, WALL),
        Vec3::new(0.0, HEIGHT * 0.5, -HALF),
    );
    slab(
        Vec3::new(WALL, HEIGHT, span),
        Vec3::new(HALF, HEIGHT * 0.5, 0.0),
    );
    // Pillars one unit wide with one-unit gaps, and a lintel closing the wall above them.
    for i in 0..7 {
        let z = -HALF + 1.0 + i as f32 * 2.0;
        slab(
            Vec3::new(WALL, HEIGHT, 1.0),
            Vec3::new(-HALF, HEIGHT * 0.5, z),
        );
    }
    slab(
        Vec3::new(WALL, 1.0, span),
        Vec3::new(-HALF, HEIGHT - 0.5, 0.0),
    );

    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(0.8, 48),
            StandardMaterial::metal_hex(0xd8b070, 0.3),
        )
        .with_xyz(-1.5, 0.8, -2.0),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.2, 1.6, 1.2), StandardMaterial::ceramic())
            .with_xyz(1.5, 0.8, -3.5),
    );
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
    let mut out = PathBuf::from("target/light_shafts.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("light_shafts [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, ROW_WIDTH, ROW_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.85, ROW_WIDTH as f32 / ROW_HEIGHT as f32, 0.1, 60.0)
        .look_at(Vec3::new(5.4, 1.7, 6.0), Vec3::new(-2.0, 1.5, -2.5))
        .into_camera();

    let plain = PostProcessConfig::new();
    // A thick haze marched no further than the hall, so the beams inside it carry the effect.
    let shafts = plain.with_light_shafts(
        LightShaftConfig::new()
            .with_intensity(1.0)
            .with_density(0.08)
            .with_max_distance(16.0),
    );
    let rows = [
        (hall(true), plain),
        (hall(true), shafts),
        (hall(false), shafts),
    ];

    let height = ROW_HEIGHT * rows.len() as u32 + GAP * (rows.len() as u32 - 1);
    let mut image = vec![0_u8; (ROW_WIDTH * height * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x05, 0x07, 0x0b, 0xff];
    }
    for (row, (scene, config)) in rows.iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        let mut composer =
            EffectComposer::with_config(&gpu.device, ROW_WIDTH, ROW_HEIGHT, 4, *config);
        renderer.render_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            scene,
            &camera,
            &target,
        );
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let start = (row as u32 * (ROW_HEIGHT + GAP) * ROW_WIDTH * 4) as usize;
        image[start..start + rgba.len()].copy_from_slice(&rgba);
    }

    write_png(&out, ROW_WIDTH, height, &image)?;
    println!("wrote {} ({ROW_WIDTH}x{height})", out.display());
    Ok(())
}
