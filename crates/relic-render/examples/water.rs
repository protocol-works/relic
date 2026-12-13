//! Headless before/after of a water surface (`Water`).
//!
//! A pond with a sloping, tiled bed, posts and a ball standing in it and stones along its
//! shore, rendered four times into one PNG:
//!
//! 1. top left, the pond as a planar `Reflector`: a perfect mirror with a hard waterline;
//! 2. top right, the pond as `Water` reflecting the scene: ripples break up the reflection and
//!    scatter the sun, the bed shows through the shallows and fades into the deep colour, and
//!    the water thins out along the shore;
//! 3. bottom left, the same water three seconds later (`Scene::time`): the ripples have moved;
//! 4. bottom right, `WaterSurface::stream` without a planar reflection: running water that
//!    reflects the sky of the scene's environment instead.
//!
//! ```bash
//! cargo run -p relic-render --example water --release -- --out target/water.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec2, Vec3};
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, EnvPreset, Mesh,
    PerspectiveCamera, PlaneGeometry, Reflector, Scene, SphereGeometry, StandardMaterial,
    Texture2D, Water, WaterSurface,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const PANEL_WIDTH: u32 = 640;
const PANEL_HEIGHT: u32 = 400;
/// Width in pixels of the dark separator between the panels.
const GAP: u32 = 6;

/// What fills the pond.
#[derive(Clone, Copy)]
enum Pond {
    Mirror,
    Water(WaterSurface),
}

/// The pond and its surroundings at `time` seconds.
fn pond_scene(pond: Pond, time: f32) -> Scene {
    let mut scene = Scene::new()
        .with_background(0xbfd8ee)
        // The preset's sun is turned to stand ahead of the camera, where the scene's sun is.
        .with_environment(
            EnvPreset::Sunset
                .config()
                .with_rotation_yaw(PI)
                .with_background_intensity(0.6),
        )
        .with_ambient_light(AmbientLight::new(0xdfe9ff, 0.35))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.22, -0.86), 2.2)
                .with_color_hex(0xffe2b8)
                .with_cast_shadow(true),
        );
    scene.time = time;

    // The bed slopes away from the near shore, where it meets the water at `z = 3`.
    let tiles = scene.add_texture(Texture2D::checkerboard(256, 8, 0xd9c9a3, 0x9c8b68));
    let bed = StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.9)
        .with_map(tiles)
        .with_uv_scale(6.0, 6.0)
        .with_rim(0.0);
    let slope = 0.14_f32;
    scene.add(
        Mesh::new(PlaneGeometry::new(40.0, 40.0), bed)
            .with_xyz(0.0, 0.0, 3.0)
            .with_rotation(Quat::from_rotation_x(-slope)),
    );
    // The far bank and what stands on it.
    let grass = StandardMaterial::dielectric_hex(0x6f8a4a, 0.95).with_rim(0.0);
    scene.add(Mesh::new(BoxGeometry::new(40.0, 4.0, 6.0), grass).with_xyz(0.0, -1.2, -15.0));
    let bark = StandardMaterial::dielectric_hex(0x5a4636, 0.9).with_rim(0.0);
    let leaves = StandardMaterial::dielectric_hex(0x3f6b34, 0.9).with_rim(0.0);
    for (i, x) in [-7.5_f32, -4.0, 2.5, 6.5].into_iter().enumerate() {
        let height = 2.6 + 0.5 * (i % 2) as f32;
        scene.add(
            Mesh::new(CylinderGeometry::new(0.16, 0.2, height, 12), bark).with_xyz(
                x,
                0.8 + height * 0.5,
                -12.6,
            ),
        );
        scene.add(Mesh::new(SphereGeometry::new(1.1, 24), leaves).with_xyz(x, 1.2 + height, -12.6));
    }
    // Posts and a ball standing in the water, and stones along the near shore.
    let paint = [0xc8402f, 0xe6b23a, 0x2f6fb3];
    for (i, hex) in paint.into_iter().enumerate() {
        let x = -3.0 + 3.0 * i as f32;
        scene.add(
            Mesh::new(
                CylinderGeometry::new(0.22, 0.22, 4.0, 20),
                StandardMaterial::dielectric_hex(hex, 0.5).with_rim(0.0),
            )
            .with_xyz(x, 0.4, -4.5 - i as f32),
        );
    }
    scene.add(
        Mesh::new(
            SphereGeometry::new(0.7, 32),
            StandardMaterial::dielectric_hex(0xf2f2f2, 0.35).with_rim(0.0),
        )
        .with_xyz(1.6, 0.35, -1.6),
    );
    let stone = StandardMaterial::dielectric_hex(0x7d7f84, 0.85).with_rim(0.0);
    for (x, z, r) in [
        (-2.6_f32, 2.2_f32, 0.42_f32),
        (-1.2, 2.7, 0.3),
        (2.9, 2.4, 0.5),
    ] {
        scene.add(Mesh::new(SphereGeometry::new(r, 20), stone).with_xyz(x, 0.0, z));
    }

    // The pond itself: a sheet over the bed, from the near shore to the far bank.
    let centre = Vec3::new(0.0, 0.0, -4.5);
    match pond {
        Pond::Mirror => {
            scene.add_reflector(Reflector::new(40.0, 15.0).with_position(centre));
        }
        Pond::Water(surface) => {
            scene.add_water(
                Water::new(40.0, 15.0)
                    .with_position(centre)
                    .with_surface(surface),
            );
        }
    }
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
    let mut out = PathBuf::from("target/water.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("water [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, PANEL_WIDTH, PANEL_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.75, PANEL_WIDTH as f32 / PANEL_HEIGHT as f32, 0.1, 200.0)
        .look_at(Vec3::new(0.0, 1.7, 6.5), Vec3::new(0.0, 0.5, -4.0))
        .into_camera();

    let lake = WaterSurface::lake()
        .with_planar_reflection(true)
        .with_resolution_scale(1.0);
    let stream = WaterSurface::stream(Vec2::new(1.2, 0.0));
    let panels = [
        (Pond::Mirror, 0.0),
        (Pond::Water(lake), 0.0),
        (Pond::Water(lake), 3.0),
        (Pond::Water(stream), 0.0),
    ];

    let width = PANEL_WIDTH * 2 + GAP;
    let height = PANEL_HEIGHT * 2 + GAP;
    let mut image = vec![0_u8; (width * height * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (panel, (pond, time)) in panels.into_iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        let scene = pond_scene(pond, time);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let x0 = (panel as u32 % 2) * (PANEL_WIDTH + GAP);
        let y0 = (panel as u32 / 2) * (PANEL_HEIGHT + GAP);
        for y in 0..PANEL_HEIGHT {
            let src = (y * PANEL_WIDTH * 4) as usize;
            let dst = (((y0 + y) * width + x0) * 4) as usize;
            let row = (PANEL_WIDTH * 4) as usize;
            image[dst..dst + row].copy_from_slice(&rgba[src..src + row]);
        }
    }

    write_png(&out, width, height, &image)?;
    println!("wrote {} ({width}x{height})", out.display());
    Ok(())
}
