//! `hero` — headless 4× MSAA render of the poster-accurate 3D beveled liquid-gold **`RELIC`**
//! voxel sculpture floating in pure `#000000` obsidian space.
//!
//! Exercises every layer of Relic in one frame via the shared [`relic_example_scenes`] crate:
//!
//! * **relic-core** — hierarchical [`Scene`] (`word → letters → 492 beveled gold meshes`),
//!   [`PerspectiveCamera`], procedural rounded/beveled [`MeshData`], and [`Scene::pick_screen`] raycasting.
//! * **relic-render** — [`Renderer`] hardware-instancing all 492 Cook-Torrance GGX [`StandardMaterial`]
//!   liquid-gold ingots into a 4× MSAA [`OffscreenTarget`].
//! * **relic-physics** — with `--pulse`, blasts a cluster of gold cubes outward in 3D flight while
//!   propagating an underdamped [`SpringValue`] shockwave across neighboring letters.
//!
//! ```text
//! cargo run -p relic-example-hero --release -- --out out/hero.png
//! cargo run -p relic-example-hero --release -- --pulse --out out/hero-pulse.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::{Path, PathBuf};

use relic::prelude::*;
use relic_example_scenes::{POSTER_GLYPHS, RelicSculpture, liquid_gold_cube_geometry};

struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    pulse: bool,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/hero.png"),
        width: 1600,
        height: 900,
        pulse: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(it.next().ok_or("--out needs a path")?),
            "--size" => {
                let v = it.next().ok_or("--size needs WxH")?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse::<u32>()?.max(1);
                args.height = h.parse::<u32>()?.max(1);
            }
            "--pulse" => args.pulse = true,
            "-h" | "--help" => {
                println!("hero [--out PATH] [--size WxH] [--pulse]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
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
    let args = parse_args()?;
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(
        &gpu.device,
        args.width,
        args.height,
        TargetFormats::default(),
    );
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let mut sculpture = RelicSculpture::new();
    if args.pulse {
        sculpture.apply_hero_pulse();
    }

    let camera = PerspectiveCamera::new(0.53, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, -0.05, 13.95), Vec3::new(0.0, -0.26, -0.35));

    // relic-core picking: verify center screen ray hits the 3D beveled gold sculpture.
    let (w, h) = (target.width() as f32, target.height() as f32);
    if let Some(hit) = sculpture.scene.pick_screen(&camera, w * 0.5, h * 0.5, w, h) {
        println!(
            "center ray struck gold node #{} at {:.2?}",
            hit.tag.index(),
            hit.point
        );
    }

    renderer.render(&gpu.device, &gpu.queue, &sculpture.scene, &camera, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(&args.out, target.width(), target.height(), &rgba)?;
    let tris_per_ingot = liquid_gold_cube_geometry().to_mesh_data().indices.len() / 3;
    println!(
        "wrote {} ({} letters, {} beveled gold cubes × {} tris{})",
        args.out.display(),
        POSTER_GLYPHS.len(),
        sculpture.scene.meshes().len(),
        tris_per_ingot,
        if args.pulse { ", shattered" } else { "" }
    );
    Ok(())
}
