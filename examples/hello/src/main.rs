//! `hello` — the smallest complete Relic program.
//!
//! Builds a 16³ voxel idol in a [`VoxelGrid`], orbits a [`SpringCamera`] around it, renders
//! with [`InstancedVoxelPass`] into an MSAA [`OffscreenTarget`], and writes PNG frames.
//!
//! ```text
//! cargo run -p relic-example-hello --release -- --out out/hello.png
//! cargo run -p relic-example-hello --release -- --frames 24 --out out/spin.png
//! ```

use std::error::Error;
use std::path::{Path, PathBuf};

use relic::prelude::*;

const BG: u32 = 0x0b0c0f;

struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    frames: u32,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/hello.png"),
        width: 960,
        height: 540,
        frames: 1,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(value()?),
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse()?;
                args.height = h.parse()?;
            }
            "--frames" => args.frames = value()?.parse::<u32>()?.max(1),
            "-h" | "--help" => {
                println!("hello [--out PATH] [--size WxH] [--frames N]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

/// A stepped obelisk with a glowing core and four ochre corner posts.
fn build_idol() -> VoxelGrid {
    let mut grid = VoxelGrid::new();
    for z in 0..14u8 {
        let r: i32 = match z {
            0 => 6,
            1 => 5,
            2..=9 => 3,
            10..=11 => 2,
            _ => 1,
        };
        for x in 0..16u8 {
            for y in 0..16u8 {
                let (dx, dy) = (x as i32 - 7, y as i32 - 7);
                if dx.abs().max(dy.abs()) > r {
                    continue;
                }
                let shell = dx.abs() == r || dy.abs() == r || z < 2 || z == 13;
                let tone = match z {
                    0 | 1 => 0,
                    _ if (4..=7).contains(&z) && dx.abs() <= 1 && dy == -r => 2,
                    _ if shell => 1,
                    _ => continue,
                };
                grid.set([x, y, z], Some(tone));
            }
        }
    }
    for (x, y) in [(2u8, 2u8), (2, 12), (12, 2), (12, 12)] {
        for z in 1..5 {
            grid.set([x, y, z], Some(3));
        }
    }
    grid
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

fn frame_path(base: &Path, frame: u32, frames: u32) -> PathBuf {
    if frames <= 1 {
        return base.to_path_buf();
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
    base.with_file_name(format!("{stem}_{frame:03}.png"))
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
    let mut voxels = InstancedVoxelPass::new(&gpu.device, target.formats(), 4096);

    let idol = build_idol();
    let palette = [
        srgb_to_linear(hex_rgb(0x3a3d44)), // plinth slate
        srgb_to_linear(hex_rgb(0xd9d4c7)), // bone
        srgb_to_linear(hex_rgb(0xffb347)), // glowing core
        srgb_to_linear(hex_rgb(0xb78a48)), // ochre posts
    ];
    let bg = srgb_to_linear(hex_rgb(BG));
    let lighting = VoxelLighting {
        fog_color: bg,
        fog_near: 18.0,
        fog_far: 48.0,
        ..VoxelLighting::default()
    };

    let mut rig = SpringCamera::new(Vec3::new(0.0, 5.5, 0.0), 0.6, 0.38, 26.0);
    for frame in 0..args.frames {
        let spin = std::f32::consts::TAU * frame as f32 / args.frames as f32;
        rig.yaw.snap(0.6 + spin);
        rig.step(1.0 / 60.0);
        let camera = rig.camera(target.aspect());

        let mut instances = Vec::with_capacity(idol.len());
        append_grid_instances(
            &mut instances,
            &idol,
            Mat4::IDENTITY,
            GridOrigin::CENTERED,
            1.0,
            &palette,
            0.04,
        );
        // Make the core cells emissive so they glow regardless of the sun.
        for (inst, voxel) in instances.iter_mut().zip(idol.iter()) {
            if voxel.tone == 2 {
                *inst = inst.emissive();
            }
        }
        voxels.upload(&gpu.queue, &camera, &lighting, &instances);

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let clear = wgpu::Color {
                r: f64::from(bg[0]),
                g: f64::from(bg[1]),
                b: f64::from(bg[2]),
                a: 1.0,
            };
            let mut pass = target.begin(&mut encoder, clear);
            voxels.draw(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let path = frame_path(&args.out, frame, args.frames);
        write_png(&path, target.width(), target.height(), &rgba)?;
        println!("wrote {} ({} voxels)", path.display(), idol.len());
    }
    Ok(())
}
