//! Headless before/after of alpha-cutout edges on foliage cards (`cutout_edges`).
//!
//! Renders the same scene twice into one PNG:
//!
//! 1. left, a plain cutout (`StandardMaterial::with_alpha_cutoff`): every pixel is kept or
//!    discarded whole, so leaf edges are jagged up close and distant cards thin out;
//! 2. right, the same material with `with_alpha_to_coverage(true)`: the edge becomes multisample
//!    coverage, which the `4×` MSAA target resolves into a smooth edge.
//!
//! The near card is a single `Mesh`, the hedge behind it one `InstancedMesh`; both are
//! double-sided and cast cutout shadows.
//!
//! ```bash
//! cargo run -p relic-render --example cutout_edges --release -- --out target/cutout-edges.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, DirectionalLight, InstancedMesh, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
    StandardMaterial, Texture2D, Transform,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const PANEL_WIDTH: u32 = 640;
const PANEL_HEIGHT: u32 = 480;
/// Width in pixels of the dark separator between the panels.
const GAP: u32 = 6;
const LEAF_TEXTURE_SIZE: u32 = 256;

/// A tiling cluster of small leaves: opaque green ellipses on a transparent ground. The colour
/// fills the whole texture, so no dark fringe bleeds into the edges.
fn leaf_texture() -> Texture2D {
    let size = LEAF_TEXTURE_SIZE as usize;
    let leaves: Vec<(f32, f32, f32, f32, f32)> = (0..90_i32)
        .map(|i| {
            let r = |channel: i32| hash(i, channel);
            (
                r(1),
                r(2),
                0.035 + 0.035 * r(3),
                0.012 + 0.014 * r(4),
                r(5) * std::f32::consts::PI,
            )
        })
        .collect();
    let mut rgba = vec![0_u8; size * size * 4];
    for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (u, v) = (
            (i % size) as f32 / size as f32,
            (i / size) as f32 / size as f32,
        );
        let mut alpha = 0.0_f32;
        let mut shade = 0.0_f32;
        for (n, &(cx, cy, long, short, angle)) in leaves.iter().enumerate() {
            // Nearest copy of the leaf on the torus, so the texture tiles.
            let dx = (u - cx + 0.5).rem_euclid(1.0) - 0.5;
            let dy = (v - cy + 0.5).rem_euclid(1.0) - 0.5;
            let (sin, cos) = angle.sin_cos();
            let along = (dx * cos + dy * sin) / long;
            let across = (dy * cos - dx * sin) / short;
            let inside = 1.0 - (along * along + across * across).sqrt();
            // A two-texel ramp at the rim gives bilinear filtering a gradient to work with.
            let a = (inside * long.min(short) * size as f32 * 0.5 + 0.5).clamp(0.0, 1.0);
            if a > alpha {
                alpha = a;
                shade = hash(n as i32, 6);
            }
        }
        let green = 0.55 + 0.4 * shade;
        *px = [
            (70.0 * green) as u8,
            (190.0 * green) as u8,
            (60.0 * green) as u8,
            (alpha * 255.0) as u8,
        ];
    }
    Texture2D::from_rgba8(LEAF_TEXTURE_SIZE, LEAF_TEXTURE_SIZE, rgba)
}

/// A meadow with one foliage card close to the camera and a hedge of them receding behind it.
fn foliage_scene(alpha_to_coverage: bool) -> Scene {
    let mut scene = Scene::new()
        .with_background(0xb9d3ea)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.5))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.9, 0.6), 1.0).with_cast_shadow(true),
        );
    let leaves = scene.add_texture(leaf_texture());
    let foliage = StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.8)
        .with_map(leaves)
        .with_alpha_cutoff(0.5)
        .with_alpha_to_coverage(alpha_to_coverage)
        .with_double_sided(true)
        .with_rim(0.0);
    scene.add(
        Mesh::new(
            PlaneGeometry::new(80.0, 80.0),
            StandardMaterial::dielectric_hex(0x6f8f4e, 0.95).with_rim(0.0),
        )
        .with_cast_shadow(false),
    );

    // `PlaneGeometry` lies flat; standing it up turns it into a card facing `+Z`.
    let upright = Quat::from_rotation_x(FRAC_PI_2);
    scene.add(
        Mesh::new(PlaneGeometry::new(2.2, 2.2), foliage)
            .with_xyz(-1.0, 1.1, 2.6)
            .with_rotation(Quat::from_rotation_y(0.25) * upright),
    );
    let hedge = (0..160_i32).map(|i| {
        let r = |channel: i32| hash(i, channel + 10);
        let depth = 1.0 + 38.0 * (i as f32 / 160.0);
        Transform::from_xyz((r(1) - 0.5) * (6.0 + depth * 0.9) + 1.5, 1.5, -depth)
            .with_rotation(Quat::from_rotation_y((r(2) - 0.5) * 1.6) * upright)
            .with_scale(Vec3::new(3.0, 1.0, 3.0))
    });
    scene.add_instanced_mesh(InstancedMesh::from_transforms(
        PlaneGeometry::new(1.0, 1.0),
        foliage.with_uv_scale(2.0, 2.0),
        hedge,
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
    let mut out = PathBuf::from("target/cutout-edges.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("cutout_edges [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, PANEL_WIDTH, PANEL_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.9, PANEL_WIDTH as f32 / PANEL_HEIGHT as f32, 0.1, 200.0)
        .look_at(Vec3::new(0.0, 1.5, 5.2), Vec3::new(0.2, 1.3, 0.0))
        .into_camera();

    let width = PANEL_WIDTH * 2 + GAP;
    let mut image = vec![0_u8; (width * PANEL_HEIGHT * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (panel, alpha_to_coverage) in [false, true].into_iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        let scene = foliage_scene(alpha_to_coverage);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let x0 = panel as u32 * (PANEL_WIDTH + GAP);
        for y in 0..PANEL_HEIGHT {
            let src = (y * PANEL_WIDTH * 4) as usize;
            let dst = ((y * width + x0) * 4) as usize;
            let row = (PANEL_WIDTH * 4) as usize;
            image[dst..dst + row].copy_from_slice(&rgba[src..src + row]);
        }
    }

    write_png(&out, width, PANEL_HEIGHT, &image)?;
    println!("wrote {} ({width}x{PANEL_HEIGHT})", out.display());
    Ok(())
}
