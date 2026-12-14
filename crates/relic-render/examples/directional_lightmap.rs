//! A normal-mapped brick wall lit only by a bake, without and with a directional lightmap
//! (`directional_lightmap`).
//!
//! Bakes a lamp that grazes a brick wall into a directional lightmap, switches every runtime
//! light off, and renders the wall twice into one PNG, side by side:
//!
//! 1. left, the lightmap without its direction texture: baked light ignores the normal map, so
//!    the bricks look painted on;
//! 2. right, with it: each pixel's normal-mapped normal rebalances the baked light toward the
//!    lamp, so the bricks keep their relief.
//!
//! ```bash
//! cargo run -p relic-render --example directional_lightmap --release -- --out target/directional_lightmap.png
//! # Also time 1920 x 1080 frames of both halves (median of seven runs, ms/frame).
//! cargo run -p relic-render --example directional_lightmap --release -- --bench 200
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::{Quat, Vec3};
use relic_core::{
    AmbientLight, BakeSettings, Camera, Mesh, PerspectiveCamera, PlaneGeometry, PointLight, Scene,
    StandardMaterial, Texture2D, TextureId, Transform, bake_scene_lightmaps, math::hash,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats, wgpu};

const PANE_WIDTH: u32 = 640;
const PANE_HEIGHT: u32 = 600;
/// Width in pixels of the dark separator between the panes.
const GAP: u32 = 6;

/// Side of the generated brick textures in texels; the pattern holds four rows of bricks.
const TEXTURE_SIDE: u32 = 256;
/// Times the brick textures repeat across the wall on each axis.
const REPEATS: f32 = 3.0;

/// Rows of bricks in one tile of the brick textures; each row holds two bricks.
const BRICK_ROWS: f32 = 4.0;

/// The brick that texel `(x, y)` falls on, as `(column, row)`, and how far along and across
/// it the texel sits (`0.0..1.0`).
fn brick_at(x: u32, y: u32) -> ((i32, i32), f32, f32) {
    let side = TEXTURE_SIDE as f32;
    let (u, v) = (x as f32 / side, y as f32 / side);
    let row = (v * BRICK_ROWS).floor();
    let shift = if row as i32 % 2 == 0 { 0.0 } else { 0.5 };
    let along = u * 2.0 + shift;
    let column = along.floor() as i32 % 2;
    (
        (column, row as i32),
        along.fract(),
        (v * BRICK_ROWS).fract(),
    )
}

/// Height of the brick pattern at texel `(x, y)`, `0.0` in the mortar up to `1.0` on a brick,
/// with a rough, chipped face.
fn brick_height(x: u32, y: u32) -> f32 {
    let side = TEXTURE_SIDE as f32;
    let rows = BRICK_ROWS;
    let (_, along, across) = brick_at(x, y);
    // Distance in texels to the nearest joint.
    let to_joint =
        (along.min(1.0 - along) * side / 2.0).min(across.min(1.0 - across) * side / rows);
    let bevel = (to_joint / 6.0).clamp(0.0, 1.0);
    let rounded = bevel * (2.0 - bevel);
    let rough = hash(x as i32 / 3, y as i32 / 3) * 0.12 + hash(x as i32, y as i32) * 0.05;
    rounded * (0.85 + rough)
}

/// The wall's albedo (sRGB) and tangent-space normal map (linear), both tiling.
fn brick_textures() -> (Texture2D, Texture2D) {
    let side = TEXTURE_SIDE;
    let height = |x: i64, y: i64| {
        let wrap = |t: i64| t.rem_euclid(i64::from(side)) as u32;
        brick_height(wrap(x), wrap(y))
    };
    let mut albedo = Vec::with_capacity((side * side * 4) as usize);
    let mut normals = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..i64::from(side) {
        for x in 0..i64::from(side) {
            let h = height(x, y);
            // Bricks a little uneven in tone, mortar pale.
            let ((column, row), ..) = brick_at(x as u32, y as u32);
            let tone = 0.85 + hash(column * 7 + row, row) * 0.3;
            let brick = [178.0 * tone, 92.0 * tone, 70.0 * tone];
            let mortar = [176.0, 170.0, 158.0];
            let mix = (h * 3.0).clamp(0.0, 1.0);
            for (b, m) in brick.iter().zip(mortar) {
                albedo.push((m + (b - m) * mix).clamp(0.0, 255.0) as u8);
            }
            albedo.push(255);

            // Slopes along `u` and `v` (texel rows run along `v`).
            let strength = 5.0;
            let du = (height(x + 1, y) - height(x - 1, y)) * strength;
            let dv = (height(x, y + 1) - height(x, y - 1)) * strength;
            let n = Vec3::new(-du, -dv, 1.0).normalize();
            for axis in [n.x, n.y, n.z] {
                normals.push(((axis * 0.5 + 0.5) * 255.0).round() as u8);
            }
            normals.push(255);
        }
    }
    (
        Texture2D::from_rgba8(side, side, albedo),
        Texture2D::from_rgba8(side, side, normals).with_srgb(false),
    )
}

/// The wall, the floor in front of it, and the lamp that grazes the wall from the left.
fn scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x0b0d12)
        .with_ambient_light(AmbientLight::new(0x9fb4d8, 0.03));
    scene.directional_light.intensity = 0.0;
    // Dim the studio reflections, which show the normal map whatever lights the wall.
    scene.environment_intensity = 0.2;
    scene.add_point_light(PointLight::new(
        Vec3::new(-3.4, 2.4, 0.7),
        0xffd8a8,
        6.0,
        16.0,
    ));

    let (albedo, normal) = brick_textures();
    let albedo = scene.add_texture(albedo);
    let normal = scene.add_texture(normal);
    let bricks = StandardMaterial::new([1.0; 3], 0.0, 0.95)
        .with_albedo_map(albedo)
        .with_normal_map(normal)
        .with_normal_scale(1.0)
        .with_uv_scale(REPEATS, REPEATS);
    scene.add_mesh(
        Mesh::new(PlaneGeometry::new(6.0, 6.0), bricks).with_transform(Transform {
            rotation: Quat::from_rotation_x(FRAC_PI_2),
            ..Transform::from_xyz(0.0, 3.0, 0.0)
        }),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(6.0, 4.0),
            StandardMaterial::new([0.42, 0.4, 0.37], 0.0, 0.95),
        )
        .with_xyz(0.0, 0.0, 2.0),
    );
    scene
}

/// The baked scene with its lightmaps' direction textures dropped.
fn without_direction(scene: &Scene) -> Scene {
    let mut flat = scene.clone();
    let nodes: Vec<_> = flat.meshes().iter().map(|entry| entry.node).collect();
    for node in nodes {
        if let Some(mesh) = flat.mesh_mut(node) {
            mesh.lightmap = mesh.lightmap.map(|mut lightmap| {
                lightmap.direction = None;
                lightmap
            });
        }
    }
    flat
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

/// Median wall time in ms of one 1920 x 1080 frame of each of `scenes`, over seven runs of
/// `frames` frames each, the scenes taking turns so drifting clocks hit both alike.
fn time_frames(
    gpu: &GpuContext,
    scenes: [&Scene; 2],
    camera: &Camera,
    frames: u32,
) -> Result<[f64; 2], Box<dyn Error>> {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, 1920, 1080, formats);
    let mut renderers = [(); 2].map(|()| Renderer::new(&gpu.device, formats));
    let mut runs = [Vec::new(), Vec::new()];
    for run in 0..8 {
        for (index, (renderer, scene)) in renderers.iter_mut().zip(scenes).enumerate() {
            let count = if run == 0 { 10 } else { frames.max(1) };
            let started = Instant::now();
            for _ in 0..count {
                renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
            }
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
            // The first run warms up pipelines and uploads.
            if run > 0 {
                runs[index].push(started.elapsed().as_secs_f64() * 1e3 / f64::from(count));
            }
        }
    }
    Ok(runs.map(|mut times| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut out = PathBuf::from("target/directional_lightmap.png");
    let mut bench = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "--bench" => bench = Some(args.next().ok_or("--bench needs a frame count")?.parse()?),
            "-h" | "--help" => {
                println!("directional_lightmap [--out PATH] [--bench FRAMES]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let mut baked = scene();
    let settings = BakeSettings::default()
        .with_texels_per_unit(10.0)
        .with_samples(128)
        .with_bounces(2)
        .with_directional(true);
    let started = Instant::now();
    let atlas: TextureId =
        bake_scene_lightmaps(&mut baked, &settings).ok_or("nothing was baked")?;
    if let Some(texture) = baked.texture(atlas) {
        println!(
            "baked a {}x{} directional atlas in {:.1?}",
            texture.width(),
            texture.height(),
            started.elapsed()
        );
    }
    baked.clear_extra_lights();
    baked.ambient_light.intensity = 0.0;
    let flat = without_direction(&baked);

    let gpu = GpuContext::headless()?;
    let camera = PerspectiveCamera::new(0.75, PANE_WIDTH as f32 / PANE_HEIGHT as f32, 0.1, 50.0)
        .look_at(Vec3::new(1.2, 1.9, 4.6), Vec3::new(-0.5, 2.0, 0.0))
        .into_camera();

    if let Some(frames) = bench {
        let [without, with] = time_frames(&gpu, [&flat, &baked], &camera, frames)?;
        println!("1920x1080 ms/frame: without direction {without:.3}, with direction {with:.3}");
        return Ok(());
    }

    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, PANE_WIDTH, PANE_HEIGHT, formats);
    let width = PANE_WIDTH * 2 + GAP;
    let mut image = vec![0_u8; (width * PANE_HEIGHT * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (pane, scene) in [&flat, &baked].into_iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        renderer.render(&gpu.device, &gpu.queue, scene, &camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let left = pane as u32 * (PANE_WIDTH + GAP);
        for (row, line) in rgba
            .as_chunks::<{ (PANE_WIDTH * 4) as usize }>()
            .0
            .iter()
            .enumerate()
        {
            let start = ((row as u32 * width + left) * 4) as usize;
            image[start..start + line.len()].copy_from_slice(line);
        }
    }

    write_png(&out, width, PANE_HEIGHT, &image)?;
    println!("wrote {} ({width}x{PANE_HEIGHT})", out.display());
    Ok(())
}
