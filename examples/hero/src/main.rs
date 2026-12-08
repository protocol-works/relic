//! `hero` — a gold, beveled-tile `RELIC` voxel sculpture.
//!
//! Exercises every layer of Relic in one frame:
//!
//! * **relic-core** — a [`SceneGraph`] (plinth → letters → tiles), cameras, a [`Raycaster`]
//!   that reports which letter sits under the viewport center.
//! * **relic-render** — [`StudioFloorPass`] with a gold membrane around the word,
//!   [`InstancedVoxelPass`] for ~200 beveled tiles, [`GlassOrbPass`] satellites, and
//!   [`TubeCurvePass`] ribbons, all into a 4× MSAA [`OffscreenTarget`].
//! * **relic-physics** — with `--scatter`, the "C" is struck and its tiles are mid-flight.
//!
//! ```text
//! cargo run -p relic-example-hero --release -- --out out/hero.png
//! cargo run -p relic-example-hero --release -- --scatter --out out/hero-scatter.png
//! ```

use std::error::Error;
use std::path::{Path, PathBuf};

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
const BG: u32 = 0x07080a;

struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    scatter: bool,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/hero.png"),
        width: 1600,
        height: 900,
        scatter: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(it.next().ok_or("--out needs a path")?),
            "--size" => {
                let v = it.next().ok_or("--size needs WxH")?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                args.width = w.parse()?;
                args.height = h.parse()?;
            }
            "--scatter" => args.scatter = true,
            "-h" | "--help" => {
                println!("hero [--out PATH] [--size WxH] [--scatter]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

/// One gold tile of the word, in world space.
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
        // Each letter leans back slightly on its own node, like type set on a stand.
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
                let shade = relic::core::math::hash((li * 64 + row * 8 + col) as i32, 3);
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
    let floor = StudioFloorPass::new(&gpu.device, &camera_binding, formats);
    let mut voxels = InstancedVoxelPass::new(&gpu.device, formats, 4096);
    let mut orbs = GlassOrbPass::new(&gpu.device, &camera_binding, formats, 64, 16);
    let mut ribbons = TubeCurvePass::new(&gpu.device, &camera_binding, formats, 2048);

    // --- Scene -------------------------------------------------------------------------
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

    // relic-core picking: which letter is under the viewport center?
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

    // relic-physics: optionally strike the "C".
    let mut sim = VoxelScatterSim::new(
        tiles.iter().map(|t| t.center).collect(),
        ScatterConfig {
            bite: 9,
            throw: 0.9,
            gravity: Vec3::new(0.0, -2.2, 0.0),
            spin_rate: 4.0,
            ..ScatterConfig::default()
        },
    );
    let sample_time = if args.scatter {
        let struck = tiles
            .iter()
            .position(|t| t.letter == 4)
            .ok_or("no tiles for C")?;
        sim.poke(struck + 6, 0.0);
        0.42
    } else {
        0.0
    };

    // --- Instances ---------------------------------------------------------------------
    let gold_hi = srgb_to_linear(hex_rgb(0xf1cf78));
    let gold = srgb_to_linear(hex_rgb(0xd4a63c));
    let gold_lo = srgb_to_linear(hex_rgb(0x9c7224));
    let slate = srgb_to_linear(hex_rgb(0x1d1f24));
    let slate_hi = srgb_to_linear(hex_rgb(0x2a2d33));
    let tilt = Quat::from_rotation_x(-0.08);

    let mut instances = Vec::with_capacity(tiles.len() * 2 + 256);
    for (i, tile) in tiles.iter().enumerate() {
        let pose = sim.pose(i, sample_time);
        if pose.scale <= 0.0 {
            continue;
        }
        let face = if tile.shade > 0.66 {
            mix_rgb(gold, gold_hi, 0.6)
        } else if tile.shade < 0.2 {
            mix_rgb(gold, gold_lo, 0.5)
        } else {
            gold
        };
        let rot = pose.rotation * tilt;
        let s = pose.scale;
        // Beveled face tile + a darker, deeper backing tile gives an extruded, inlaid look.
        instances.push(
            VoxelInstance::cuboid(
                pose.position,
                Vec3::new(0.9, 0.9, 0.42) * CELL * s,
                rot,
                face,
            )
            .with_glow(0.08),
        );
        instances.push(VoxelInstance::cuboid(
            pose.position + rot * Vec3::new(0.0, 0.0, -0.3 * CELL),
            Vec3::new(0.98, 0.98, 0.5) * CELL * s,
            rot,
            gold_lo,
        ));
    }
    // A stepped slate plinth under the word.
    for (step, (w, h, y)) in [(14.0f32, 0.22f32, 0.11f32), (13.2, 0.2, 0.32)]
        .iter()
        .enumerate()
    {
        let segments = 24;
        for k in 0..segments {
            let x = -w * 0.5 + (k as f32 + 0.5) * w / segments as f32;
            let c = if (k + step) % 2 == 0 { slate } else { slate_hi };
            instances.push(VoxelInstance::cuboid(
                Vec3::new(x, *y, 0.0),
                Vec3::new(w / segments as f32 * 0.97, *h, 1.5 - step as f32 * 0.25),
                Quat::IDENTITY,
                c,
            ));
        }
    }

    let bg = srgb_to_linear(hex_rgb(BG));
    let lighting = VoxelLighting {
        sun_dir: Vec3::new(-0.45, 0.8, 0.65),
        ambient: 0.42,
        diffuse: 0.78,
        fog_color: bg,
        fog_near: 13.0,
        fog_far: 32.0,
        bevel: 0.16,
    };
    voxels.upload(&gpu.queue, &camera, &lighting, &instances);

    // Floor: one membrane-enclosed footprint per letter, so a gold contour hugs the word.
    let rings: Vec<GroundRing> = letter_bounds
        .iter()
        .map(|(li, b)| {
            let c = b.center();
            let kind = if *li == 2 {
                RingKind::Home
            } else {
                RingKind::Member
            };
            GroundRing::new(c.x, 0.15, 0.55, kind, gold)
        })
        .collect();
    let style = FloorStyle {
        membrane_line: mix_rgb(gold, gold_hi, 0.3),
        membrane_fill: [0.03, 0.022, 0.01],
        membrane_pad: 0.95,
        membrane_blend: 1.4,
        fade_start: 6.5,
        fade_end: 15.0,
        extent: 20.0,
    };
    floor.upload(&gpu.queue, &style, &rings);
    camera_binding.write(&gpu.queue, &SceneUniforms::new(&camera, bg, 1.2));

    // Satellites: glass orbs with glowing cores, linked to the word by ribbons.
    let teal = srgb_to_linear(hex_rgb(0x4f9e9b));
    let clay = srgb_to_linear(hex_rgb(0xc4704f));
    let satellites = [
        (Vec3::new(-5.4, 3.4, -1.6), 0.55, teal),
        (Vec3::new(5.2, 3.0, -1.2), 0.62, clay),
        (Vec3::new(0.4, 4.3, -3.4), 0.45, gold_hi),
    ];
    let mut orb_list: Vec<SphereInstance> = satellites
        .iter()
        .map(|&(p, r, c)| SphereInstance::orb(p, r, c).highlighted(0.35))
        .collect();
    sort_back_to_front(&mut orb_list, camera.eye);
    let dots: Vec<SphereInstance> = satellites
        .iter()
        .map(|&(p, r, c)| SphereInstance::dot(p, r * 0.22, c, 0.9))
        .collect();
    orbs.upload(&gpu.queue, &dots, &orb_list);

    let mut ribbon_verts = Vec::new();
    for &(p, _, c) in &satellites {
        let anchor = Vec3::new(p.x * 0.35, 2.0, 0.0);
        let ctrl = (p + anchor) * 0.5 + Vec3::Y * 1.2;
        push_ribbon(
            &mut ribbon_verts,
            anchor,
            ctrl,
            p,
            0.07,
            [c[0], c[1], c[2], 0.7],
            32,
            camera.eye,
        );
    }
    ribbons.upload(&gpu.queue, &ribbon_verts);

    // --- Render ------------------------------------------------------------------------
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let clear = wgpu::Color {
            r: f64::from(bg[0]),
            g: f64::from(bg[1]),
            b: f64::from(bg[2]),
            a: 1.0,
        };
        let mut pass = target.begin(&mut encoder, clear);
        floor.draw(&mut pass);
        voxels.draw(&mut pass);
        orbs.draw_dots(&mut pass, &camera_binding);
        ribbons.draw(&mut pass, &camera_binding);
        orbs.draw_glass(&mut pass, &camera_binding);
    }
    gpu.queue.submit([encoder.finish()]);

    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(&args.out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({} tiles, {} instances{})",
        args.out.display(),
        tiles.len(),
        instances.len(),
        if args.scatter { ", scattered" } else { "" }
    );
    Ok(())
}
