//! `hello` — Relic's 6-material studio showcase using the high-level Three.js-style `Scene`
//! and `Renderer` API.
//!
//! ```text
//! cargo run -p relic-example-hello --release -- --out out/hello.png
//! cargo run -p relic-example-hello --release -- --frames 24 --out out/materials.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

use relic::prelude::*;

const BG: u32 = 0x07080b;

struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    frames: u32,
    shadows: bool,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/hello.png"),
        width: 1280,
        height: 720,
        frames: 1,
        shadows: true,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(value()?),
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse::<u32>()?.max(1);
                args.height = h.parse::<u32>()?.max(1);
            }
            "--frames" => args.frames = value()?.parse::<u32>()?.max(1),
            "--no-shadows" => args.shadows = false,
            "-h" | "--help" => {
                println!("hello [--out PATH] [--size WxH] [--frames N] [--no-shadows]");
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

fn frame_path(base: &Path, frame: u32, frames: u32) -> PathBuf {
    if frames <= 1 {
        return base.to_path_buf();
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
    base.with_file_name(format!("{stem}_{frame:03}.png"))
}

fn build_materials_scene(shadows: bool) -> (Scene, [&'static str; 6]) {
    let mut scene = Scene::new()
        .with_background(BG)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.26))
        // Low, side-swept studio key light: soft 9-tap PCF shadows from every sphere fall across
        // its gold plate and streak onto the runway.
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.74, 0.52, 0.18), 2.0)
                .with_color_hex(0xfff4e6)
                .with_cast_shadow(shadows),
        )
        .with_fog(Fog::new(BG, 14.0, 36.0));

    let slate = StandardMaterial::from_hex(0x454a55)
        .with_metallic(0.10)
        .with_roughness(0.62);
    let runway = StandardMaterial::from_hex(0x50555f)
        .with_metallic(0.05)
        .with_roughness(0.78);
    scene.add(Mesh::new(BoxGeometry::new(13.8, 0.16, 3.6), runway).with_xyz(0.0, 0.08, -0.05));

    let swatches: [(&str, StandardMaterial, u32); 6] = [
        ("Liquid Gold", StandardMaterial::gold(), 0xf4c75c),
        ("Brushed Chrome", StandardMaterial::chrome(), 0xd4dce6),
        ("Burnished Copper", StandardMaterial::copper(), 0xd6754b),
        ("Matte Obsidian", StandardMaterial::obsidian(), 0x4f9e9b),
        ("Satin Ceramic", StandardMaterial::ceramic(), 0xf4c75c),
        (
            "Emissive Amber Core",
            StandardMaterial::amber_core(),
            0xff9a28,
        ),
    ];

    let gallery = scene.add_group("gallery", Transform::IDENTITY);
    for (i, &(name, material, trim_hex)) in swatches.iter().enumerate() {
        let t = i as f32 / (swatches.len() - 1) as f32 - 0.5;
        let x = t * 10.6;
        let z = (t.abs() * 1.8).powi(2) * 0.45 - 0.35;

        let pedestal = scene.add_group_to(gallery, name, Transform::from_xyz(x, 0.0, z));
        scene.add_mesh_to(
            pedestal,
            Mesh::new(BoxGeometry::new(1.32, 0.42, 1.32), slate).with_xyz(0.0, 0.36, 0.0),
        );
        let trim = StandardMaterial::metal_hex(trim_hex, 0.22).with_metallic(0.55);
        scene.add_mesh_to(
            pedestal,
            Mesh::new(BoxGeometry::new(1.04, 0.08, 1.04), trim)
                .with_xyz(0.0, 0.61, 0.0)
                .with_rotation(Quat::from_rotation_y(i as f32 * 0.12)),
        );
        scene.add_mesh_to(
            pedestal,
            Mesh::new(SphereGeometry::new(0.76, 64), material)
                .with_name(name)
                .with_xyz(0.0, 1.48, 0.0),
        );
    }

    let ring_pts: Vec<Vec3> = (0..72)
        .map(|k| {
            let a = TAU * k as f32 / 72.0;
            Vec3::new(
                a.cos() * 6.6,
                0.2 + (a * 2.0).sin() * 0.08,
                a.sin() * 1.9 - 0.05,
            )
        })
        .collect();
    scene.add_ribbon(RibbonCurve::polyline_hex(
        ring_pts, true, 0.055, 0xf4c75c, 0.65,
    ));
    scene.add_ribbon(RibbonCurve::bezier_hex(
        Vec3::new(-5.8, 2.5, -1.2),
        Vec3::new(0.0, 3.35, -2.0),
        Vec3::new(5.8, 2.5, -1.2),
        0.06,
        0xf4c75c,
        0.55,
        40,
    ));

    (scene, swatches.map(|s| s.0))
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
    let (mut scene, names) = build_materials_scene(args.shadows);
    scene.time = 1.0;

    let mut rig = SpringCamera::new(Vec3::new(0.0, 1.32, 0.0), 0.08, 0.22, 12.6).with_fov_y(0.58);

    for frame in 0..args.frames {
        let spin = TAU * frame as f32 / args.frames as f32;
        rig.yaw.snap(0.08 + spin);
        rig.step(1.0 / 60.0);
        let camera = rig.camera(target.aspect());

        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);

        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let path = frame_path(&args.out, frame, args.frames);
        write_png(&path, target.width(), target.height(), &rgba)?;
        println!(
            "wrote {} ({} materials: {})",
            path.display(),
            names.len(),
            names.join(", ")
        );
    }
    Ok(())
}
