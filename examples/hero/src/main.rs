//! `hero` — a 3D metallic gold, beveled-tile `RELIC` sculpture.
//!
//! Exercises every layer of Relic in one frame:
//!
//! * **relic-core** — a [`SceneGraph`] (plinth → letters → tiles), perspective [`Camera`],
//!   procedural [`box_mesh`] / [`sphere_mesh`], and a [`Raycaster`] that reports which letter
//!   sits under the viewport center.
//! * **relic-render** — [`InstancedMeshPass`] with per-instance Cook-Torrance [`Material`]
//!   (`metallic`, `roughness`, `emissive`) for ~200 beveled gold tiles, architectural plinth,
//!   and orbital metallic spheres, plus [`RibbonPass`] light curves into a 4× MSAA
//!   [`OffscreenTarget`].
//! * **relic-physics** — with `--pulse`, an elastic [`SpringValue`] wave elevates and tilts the
//!   rightmost tiles as if struck.
//!
//! ```text
//! cargo run -p relic-example-hero --release -- --out out/hero.png
//! cargo run -p relic-example-hero --release -- --pulse --out out/hero-pulse.png
//! ```

use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

use relic::core::math::hash;
use relic::prelude::*;

const GLYPHS: [(char, [&str; 7]); 5] = [
    (
        'R',
        [
            "####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#",
        ],
    ),
    (
        'E',
        [
            "#####", "#....", "#....", "####.", "#....", "#....", "#####",
        ],
    ),
    (
        'L',
        [
            "#....", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
    ),
    (
        'I',
        [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
    ),
    (
        'C',
        [
            ".####", "#....", "#....", "#....", "#....", "#....", ".####",
        ],
    ),
];

/// World size of one tile cell.
const CELL: f32 = 0.34;
const LETTER_GAP: f32 = 1.6;
const BG: u32 = 0x07080b;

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

struct Tile {
    letter: usize,
    center: Vec3,
    shade: f32,
}

fn build_word(scene: &mut SceneGraph) -> (Vec<Tile>, Vec<(usize, Aabb)>) {
    let word_width =
        GLYPHS.len() as f32 * 5.0 * CELL + (GLYPHS.len() - 1) as f32 * LETTER_GAP * CELL;
    let plinth = scene.add_root("plinth", Transform::from_xyz(0.0, 0.42, 0.0));
    let mut tiles = Vec::new();
    let mut bounds = Vec::new();
    for (li, (name, rows)) in GLYPHS.iter().enumerate() {
        let x0 = -word_width * 0.5 + li as f32 * (5.0 + LETTER_GAP) * CELL;
        let letter = scene.add_child(
            plinth,
            name.to_string(),
            Transform::from_xyz(x0, 0.0, 0.0).with_rotation(Quat::from_rotation_x(-0.08)),
        );
        let world = scene.world_matrix(letter);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for (row, line) in rows.iter().enumerate() {
            for (col, ch) in line.bytes().enumerate() {
                if ch != b'#' {
                    continue;
                }
                let local = Vec3::new((col as f32 + 0.5) * CELL, (6.5 - row as f32) * CELL, 0.0);
                let center = world.transform_point3(local);
                lo = lo.min(center);
                hi = hi.max(center);
                let shade = hash((li * 64 + row * 8 + col) as i32, 3);
                tiles.push(Tile {
                    letter: li,
                    center,
                    shade,
                });
            }
        }
        bounds.push((
            li,
            Aabb::new(lo - Vec3::splat(CELL * 0.6), hi + Vec3::splat(CELL * 0.6)),
        ));
    }
    (tiles, bounds)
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
    let formats = target.formats();

    let camera_binding = CameraBinding::new(&gpu.device);
    let mut boxes = InstancedMeshPass::boxes(&gpu.device, formats, 4096);
    let mut spheres = InstancedMeshPass::spheres(&gpu.device, formats, 32, 48, 64);
    let mut ribbons = RibbonPass::new(&gpu.device, &camera_binding, formats, 4096);

    let mut scene = SceneGraph::new();
    let (tiles, letter_bounds) = build_word(&mut scene);

    let camera = Camera::perspective(
        Vec3::new(1.5, 4.1, 13.8),
        Vec3::new(0.0, 1.55, 0.0),
        Vec3::Y,
        0.62,
        target.aspect(),
        0.1,
        80.0,
    );

    // relic-core picking: which letter sits under the viewport center?
    let mut picker = Raycaster::new();
    picker.extend(letter_bounds.iter().map(|&(li, b)| Collider::aabb(li, b)));
    let center_ray = camera.screen_ray(
        target.width() as f32 * 0.5,
        target.height() as f32 * 0.5,
        target.width() as f32,
        target.height() as f32,
    );
    if let Some(hit) = picker.cast(&center_ray) {
        println!("center of frame looks at '{}'", GLYPHS[hit.tag].0);
    }

    let gold_hi = srgb_to_linear(hex_rgb(0xf6d57a));
    let gold = srgb_to_linear(hex_rgb(0xdba93e));
    let gold_lo = srgb_to_linear(hex_rgb(0x9a6f20));
    let slate = srgb_to_linear(hex_rgb(0x1b1d23));
    let slate_hi = srgb_to_linear(hex_rgb(0x272a32));
    let tilt = Quat::from_rotation_x(-0.08);

    let mut box_instances = Vec::with_capacity(tiles.len() * 2 + 128);
    for (i, tile) in tiles.iter().enumerate() {
        let mut spring = SpringValue::underdamped(0.0, 140.0, 0.38);
        if args.pulse && tile.letter >= 3 {
            spring.impulse(7.5 - (i % 5) as f32 * 0.9);
            for _ in 0..14 {
                spring.step(1.0 / 60.0);
            }
        }
        let lift = spring.value;
        let (face_rgb, rough) = if tile.shade > 0.66 {
            (mix_rgb(gold, gold_hi, 0.65), 0.10)
        } else if tile.shade < 0.2 {
            (mix_rgb(gold, gold_lo, 0.45), 0.24)
        } else {
            (gold, 0.16)
        };
        let face_mat = Material::metal(face_rgb, rough)
            .with_emissive((lift.abs() * 0.45).min(0.8))
            .with_rim(0.35);
        let back_mat = Material::metal(gold_lo, 0.34);

        let rot = Quat::from_rotation_y(lift * 0.35) * tilt;
        let pos = tile.center + Vec3::new(0.0, lift * 0.18, lift * 0.55);
        box_instances.push(
            InstanceData::box_at(pos, Vec3::new(0.9, 0.9, 0.42) * CELL, rot, face_rgb)
                .with_material(face_mat),
        );
        box_instances.push(
            InstanceData::box_at(
                pos + rot * Vec3::new(0.0, 0.0, -0.3 * CELL),
                Vec3::new(0.98, 0.98, 0.5) * CELL,
                rot,
                gold_lo,
            )
            .with_material(back_mat),
        );
    }

    // Stepped dark-slate architectural plinth.
    for (step, &(w, h, y)) in [(14.0_f32, 0.22_f32, 0.11_f32), (13.2, 0.2, 0.32)]
        .iter()
        .enumerate()
    {
        let segments = 24;
        for k in 0..segments {
            let x = -w * 0.5 + (k as f32 + 0.5) * w / segments as f32;
            let c = if (k + step) % 2 == 0 { slate } else { slate_hi };
            let mat = Material::new(c, 0.2, 0.62);
            box_instances.push(
                InstanceData::box_at(
                    Vec3::new(x, y, 0.0),
                    Vec3::new(w / segments as f32 * 0.97, h, 1.5 - step as f32 * 0.25),
                    Quat::IDENTITY,
                    c,
                )
                .with_material(mat),
            );
        }
    }

    let bg = srgb_to_linear(hex_rgb(BG));
    let box_lighting = Lighting {
        sun_dir: Vec3::new(-0.45, 0.82, 0.68),
        ambient: 0.36,
        diffuse: 1.18,
        specular: 1.05,
        rim_light: 0.45,
        bevel: 0.16,
        fog_color: bg,
        fog_near: 14.0,
        fog_far: 34.0,
    };
    let sphere_lighting = Lighting {
        bevel: 0.0,
        ..box_lighting
    };
    boxes.upload(&gpu.queue, &camera, &box_lighting, &box_instances);

    // Orbital metallic & emissive accent spheres linked by glowing 3D ribbons.
    let titanium = srgb_to_linear(hex_rgb(0xd4dce6));
    let copper = srgb_to_linear(hex_rgb(0xd6754b));
    let satellites = [
        (
            Vec3::new(-5.3, 3.35, -1.5),
            0.52,
            Material::metal(titanium, 0.12).with_rim(0.4),
            titanium,
        ),
        (
            Vec3::new(5.15, 3.0, -1.2),
            0.58,
            Material::metal(copper, 0.14).with_rim(0.4),
            copper,
        ),
        (
            Vec3::new(0.35, 4.25, -3.2),
            0.44,
            Material::metal(gold_hi, 0.07).with_emissive(0.25),
            gold_hi,
        ),
    ];
    let sphere_instances: Vec<InstanceData> = satellites
        .iter()
        .map(|&(p, r, mat, _)| InstanceData::sphere(p, r, mat.color).with_material(mat))
        .collect();
    spheres.upload(&gpu.queue, &camera, &sphere_lighting, &sphere_instances);

    camera_binding.write(&gpu.queue, &SceneUniforms::new(&camera, bg, 1.2));
    let mut ribbon_verts = Vec::new();
    for &(p, _, _, c) in &satellites {
        let anchor = Vec3::new(p.x * 0.35, 2.0, 0.0);
        let ctrl = (p + anchor) * 0.5 + Vec3::Y * 1.2;
        push_ribbon(
            &mut ribbon_verts,
            anchor,
            ctrl,
            p,
            0.065,
            [c[0], c[1], c[2], 0.72],
            32,
            camera.eye,
        );
    }
    let ring_pts: Vec<Vec3> = (0..80)
        .map(|k| {
            let a = TAU * k as f32 / 80.0;
            Vec3::new(a.cos() * 7.2, 0.06, a.sin() * 1.35)
        })
        .collect();
    push_polyline_ribbon(
        &mut ribbon_verts,
        &ring_pts,
        true,
        0.055,
        [gold_hi[0], gold_hi[1], gold_hi[2], 0.78],
        camera.eye,
    );
    ribbons.upload(&gpu.queue, &ribbon_verts);

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let clear = wgpu::Color {
            r: f64::from(bg[0]),
            g: f64::from(bg[1]),
            b: f64::from(bg[2]),
            a: 1.0,
        };
        let mut pass = target.begin(&mut encoder, clear);
        boxes.draw(&mut pass);
        spheres.draw(&mut pass);
        ribbons.draw(&mut pass, &camera_binding);
    }
    gpu.queue.submit([encoder.finish()]);

    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(&args.out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({} tiles, {} box instances{})",
        args.out.display(),
        tiles.len(),
        box_instances.len(),
        if args.pulse { ", pulsed" } else { "" }
    );
    Ok(())
}
