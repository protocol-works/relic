//! A stone-tiled floor beside a brick wall, without and with detail maps and parallax
//! occlusion (`surface_detail`).
//!
//! Renders four panes into one PNG:
//!
//! 1. top left, the plain materials from a distance: the `4 × 4` block of floor tiles and the
//!    block of bricks repeat visibly;
//! 2. top right, the same with a grain detail map tiled at a scale that does not divide the
//!    base one, which breaks the repetition up;
//! 3. bottom left, a close-up at a grazing angle with the detail map only: mortar and grout are
//!    painted on;
//! 4. bottom right, the same with parallax occlusion: the joints sink behind the tile and brick
//!    edges.
//!
//! ```bash
//! cargo run -p relic-render --example surface_detail --release -- --out target/surface_detail.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};

use glam::Vec3;
use relic_core::{Camera, PerspectiveCamera, Scene};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

#[path = "shared/surface_detail_scene.rs"]
mod surface_detail_scene;
use surface_detail_scene::{Layers, scene};

const PANE_WIDTH: u32 = 640;
const PANE_HEIGHT: u32 = 400;
/// Width in pixels of the dark separator between the panes.
const GAP: u32 = 6;

fn camera(eye: Vec3, target: Vec3, fov_y: f32) -> Camera {
    PerspectiveCamera::new(fov_y, PANE_WIDTH as f32 / PANE_HEIGHT as f32, 0.05, 80.0)
        .look_at(eye, target)
        .into_camera()
}

/// Down the length of the floor, the wall on the left.
fn far_camera() -> Camera {
    camera(Vec3::new(2.0, 1.8, 11.0), Vec3::new(-1.2, 0.2, -6.0), 0.85)
}

/// Low over the floor where it meets the wall.
fn close_camera() -> Camera {
    camera(Vec3::new(-1.7, 0.8, 2.0), Vec3::new(-4.0, 0.45, -0.2), 0.7)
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
    let mut out = PathBuf::from("target/surface_detail.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("surface_detail [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let plain = scene(Layers {
        detail: false,
        parallax: false,
    });
    let detailed = scene(Layers {
        detail: true,
        parallax: false,
    });
    let full = scene(Layers {
        detail: true,
        parallax: true,
    });
    let panes: [(&Scene, Camera); 4] = [
        (&plain, far_camera()),
        (&detailed, far_camera()),
        (&detailed, close_camera()),
        (&full, close_camera()),
    ];

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, PANE_WIDTH, PANE_HEIGHT, formats);
    let (width, height) = (PANE_WIDTH * 2 + GAP, PANE_HEIGHT * 2 + GAP);
    let mut image = vec![0_u8; (width * height * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (pane, (scene, camera)) in panes.iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        // A few frames, so the shadow cascades settle on the view.
        for _ in 0..3 {
            renderer.render(&gpu.device, &gpu.queue, scene, camera, &target);
        }
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let left = (pane as u32 % 2) * (PANE_WIDTH + GAP);
        let top = (pane as u32 / 2) * (PANE_HEIGHT + GAP);
        for (row, line) in rgba
            .as_chunks::<{ (PANE_WIDTH * 4) as usize }>()
            .0
            .iter()
            .enumerate()
        {
            let start = (((top + row as u32) * width + left) * 4) as usize;
            image[start..start + line.len()].copy_from_slice(line);
        }
    }

    write_png(&out, width, height, &image)?;
    println!("wrote {} ({width}x{height})", out.display());
    Ok(())
}
