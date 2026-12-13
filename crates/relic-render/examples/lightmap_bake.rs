//! Headless bake of a room with the CPU lightmap baker (`lightmap_bake`).
//!
//! Renders the same room twice into one PNG, top to bottom:
//!
//! 1. lit at runtime by a shadow-mapped spot light, a point light, an area light and a flat
//!    ambient term;
//! 2. lit by baked light alone, with every runtime light switched off. `bake_scene_lightmaps`
//!    path-traces those lights into one lightmap atlas, generating lightmap UVs for the boxes,
//!    so shadows are soft, corners darken and the red wall tints the floor beside it. The small
//!    sphere stands for an object that moves: it has no lightmap and is lit by an irradiance
//!    volume from `bake_irradiance_volume`.
//!
//! ```bash
//! cargo run -p relic-render --example lightmap_bake --release -- --out target/lightmap_bake.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BakeSettings, BoxGeometry, Mesh, PerspectiveCamera, PlaneGeometry, PointLight,
    RectAreaLight, Scene, SphereGeometry, SpotLight, StandardMaterial, Transform,
    bake_irradiance_volume, bake_scene_lightmaps,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const ROW_WIDTH: u32 = 960;
const ROW_HEIGHT: u32 = 420;
/// Height in pixels of the dark separator between rows.
const GAP: u32 = 6;

/// Centre and radius of the sphere that stands for a moving object.
const MOVER: Vec3 = Vec3::new(1.4, 0.35, 2.2);
const MOVER_RADIUS: f32 = 0.35;

fn matte(color: [f32; 3]) -> StandardMaterial {
    StandardMaterial::new(color, 0.0, 0.9)
}

/// The static room and its lights.
fn room() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x0b0d12)
        .with_ambient_light(AmbientLight::new(0xbfd4ff, 0.12));
    scene.directional_light.intensity = 0.0;
    scene.add_spot_light(
        SpotLight::new(
            Vec3::new(-2.5, 5.5, 3.0),
            Vec3::new(0.45, -1.0, -0.55),
            0xffe2b8,
            9.0,
            18.0,
            0.6,
        )
        .with_cast_shadow(true),
    );
    scene.add_point_light(PointLight::new(
        Vec3::new(3.2, 1.6, -2.6),
        0x8fb4ff,
        1.2,
        9.0,
    ));
    scene.add_rect_area_light(RectAreaLight::look_at(
        Vec3::new(4.6, 2.6, 1.0),
        Vec3::new(0.0, 0.6, 0.0),
        0xfff1dd,
        1.6,
        1.6,
        2.2,
    ));

    let wall = |rotation: Quat, position: Vec3, color| {
        Mesh::new(PlaneGeometry::new(10.0, 10.0), matte(color)).with_transform(Transform {
            rotation,
            ..Transform::from_translation(position)
        })
    };
    scene.add_mesh(wall(Quat::IDENTITY, Vec3::ZERO, [0.78, 0.76, 0.72]));
    scene.add_mesh(wall(
        Quat::from_rotation_x(FRAC_PI_2),
        Vec3::new(0.0, 5.0, -5.0),
        [0.72, 0.74, 0.78],
    ));
    scene.add_mesh(wall(
        Quat::from_rotation_z(-FRAC_PI_2),
        Vec3::new(-5.0, 5.0, 0.0),
        [0.8, 0.12, 0.1],
    ));
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(1.6, 2.4, 1.6), matte([0.85, 0.85, 0.82]))
            .with_xyz(-1.6, 1.2, -1.4)
            .with_rotation(Quat::from_rotation_y(0.5)),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::cube(1.1), matte([0.25, 0.5, 0.8]))
            .with_xyz(1.5, 0.55, -0.4)
            .with_rotation(Quat::from_rotation_y(-0.35)),
    );
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.8, 40), matte([0.9, 0.75, 0.3])).with_xyz(-0.2, 0.8, 1.4),
    );
    scene
}

fn add_mover(scene: &mut Scene) {
    scene.add_mesh(
        Mesh::new(
            SphereGeometry::new(MOVER_RADIUS, 32),
            matte([0.9, 0.9, 0.9]),
        )
        .with_position(MOVER),
    );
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
    let mut out = PathBuf::from("target/lightmap_bake.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("lightmap_bake [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let mut realtime = room();
    add_mover(&mut realtime);

    // Bake the room without the mover, then switch off everything that was baked.
    let mut baked = room();
    let settings = BakeSettings::default()
        .with_texels_per_unit(14.0)
        .with_samples(192)
        .with_bounces(3);
    let started = Instant::now();
    let atlas = bake_scene_lightmaps(&mut baked, &settings).ok_or("nothing was baked")?;
    let volume = bake_irradiance_volume(
        &baked,
        Vec3::new(-4.5, 0.3, -4.5),
        Vec3::new(4.5, 4.0, 4.5),
        [10, 5, 10],
        &settings,
    );
    if let Some(texture) = baked.texture(atlas) {
        println!(
            "baked a {}x{} atlas and {} probes in {:.1?}",
            texture.width(),
            texture.height(),
            volume.counts().iter().product::<u32>(),
            started.elapsed()
        );
    }
    baked.clear_extra_lights();
    baked.ambient_light.intensity = 0.0;
    baked.irradiance_volume = Some(volume);
    add_mover(&mut baked);

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, ROW_WIDTH, ROW_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.7, ROW_WIDTH as f32 / ROW_HEIGHT as f32, 0.1, 80.0)
        .look_at(Vec3::new(2.4, 3.6, 8.4), Vec3::new(-0.4, 1.0, -0.8))
        .into_camera();

    let rows = [realtime, baked];
    let height = ROW_HEIGHT * rows.len() as u32 + GAP * (rows.len() as u32 - 1);
    let mut image = vec![0_u8; (ROW_WIDTH * height * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (row, scene) in rows.iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let start = (row as u32 * (ROW_HEIGHT + GAP) * ROW_WIDTH * 4) as usize;
        image[start..start + rgba.len()].copy_from_slice(&rgba);
    }

    write_png(&out, ROW_WIDTH, height, &image)?;
    println!("wrote {} ({ROW_WIDTH}x{height})", out.display());
    Ok(())
}
