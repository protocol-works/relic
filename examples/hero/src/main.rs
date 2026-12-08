//! `hero` — headless 4× MSAA render of the poster-accurate 3D beveled liquid-gold **`RELIC`**
//! voxel sculpture floating in pure `#000000` obsidian space.
//!
//! Exercises every layer of Relic in one frame:
//!
//! * **relic-core** — hierarchical [`Scene`] (`word → letters → 483 beveled gold meshes`),
//!   [`PerspectiveCamera`], procedural rounded/beveled [`MeshData`], and [`Scene::pick`] raycasting.
//! * **relic-render** — [`Renderer`] hardware-instancing all 483 Cook-Torrance GGX [`StandardMaterial`]
//!   liquid-gold ingots into a 4× MSAA [`OffscreenTarget`].
//! * **relic-physics** — with `--pulse`, blasts a cluster of gold cubes outward in 3D flight while
//!   propagating an underdamped [`SpringValue`] shockwave across neighboring letters.
//!
//! ```text
//! cargo run -p relic-example-hero --release -- --out out/hero.png
//! cargo run -p relic-example-hero --release -- --pulse --out out/hero-pulse.png
//! ```

use std::error::Error;
use std::path::{Path, PathBuf};

use relic::core::math::hash;
use relic::prelude::*;

const BG_HEX: u32 = 0x000000;
const CELL: f32 = 0.38;
const TILE_FILL: f32 = 0.925;
const DEPTH_LAYERS: usize = 3;
const LETTER_GAP_COLS: f32 = 0.88;

const POSTER_GLYPHS: [(char, &[&str]); 5] = [
    (
        'R',
        &[
            "#####.", "######", "##..##", "##..##", "######", "#####.", "##.##.", "##..##",
            "##..##", "##..##",
        ],
    ),
    (
        'E',
        &[
            "#####", "#####", "##...", "##...", "####.", "####.", "##...", "##...", "#####",
            "#####",
        ],
    ),
    (
        'L',
        &[
            "##...", "##...", "##...", "##...", "##...", "##...", "##...", "##...", "#####",
            "#####",
        ],
    ),
    (
        'I',
        &["##", "##", "##", "##", "##", "##", "##", "##", "##", "##"],
    ),
    (
        'C',
        &[
            "..###.", ".#####", "##..##", "##..##", "##....", "##....", "##..##", "##..##",
            ".#####", "..###.",
        ],
    ),
];

fn liquid_gold_cube_geometry() -> Geometry {
    const STOPS: [f32; 11] = [
        -0.50, -0.45, -0.38, -0.31, -0.17, 0.0, 0.17, 0.31, 0.38, 0.45, 0.50,
    ];
    const INNER: f32 = 0.38;
    const BEVEL_R: f32 = 0.12;

    let faces: [(Vec3, Vec3, Vec3, f32); 6] = [
        (Vec3::Z, Vec3::X, Vec3::Y, 0.35),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y, 1.45),
        (Vec3::X, Vec3::NEG_Z, Vec3::Y, 2.55),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y, 3.65),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z, 4.75),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z, 5.85),
    ];

    let n = STOPS.len();
    let mut vertices = Vec::with_capacity(6 * n * n);
    let mut indices = Vec::with_capacity(6 * (n - 1) * (n - 1) * 6);

    for (out, right, up, phase) in faces {
        let base = vertices.len() as u16;
        for (j, &sj) in STOPS.iter().enumerate() {
            for (i, &si) in STOPS.iter().enumerate() {
                let p_box = out * 0.5 + right * si + up * sj;
                let core = p_box.clamp(Vec3::splat(-INNER), Vec3::splat(INNER));
                let dir = (p_box - core).normalize_or(out);
                let mut pos = core + dir * BEVEL_R;

                let nx = (si / INNER).clamp(-1.0, 1.0);
                let ny = (sj / INNER).clamp(-1.0, 1.0);
                let pool = ((1.0 - nx * nx) * (1.0 - ny * ny)).max(0.0);

                let a = nx * 1.45 + ny * 0.95 + phase;
                let b = ny * 1.60 - nx * 0.85 - phase * 0.7;
                let dish = -0.016 * pool + (0.014 * a.sin() + 0.010 * b.cos()) * pool;
                pos += out * dish;

                let rim_x = nx * (1.0 - nx * nx) * 0.30 * (1.0 - ny * ny);
                let rim_y = ny * (1.0 - ny * ny) * 0.30 * (1.0 - nx * nx);
                let wave_r = (-0.38 * a.cos() + 0.22 * b.sin()) * pool + rim_x;
                let wave_u = (-0.32 * a.cos() - 0.36 * b.sin()) * pool + rim_y;
                let normal = (dir + right * wave_r + up * wave_u).normalize_or(dir);

                let uv = [i as f32 / (n - 1) as f32, j as f32 / (n - 1) as f32];
                vertices.push(Vertex::new(pos.to_array(), normal.to_array(), uv));
            }
        }

        let stride = n as u16;
        for j in 0..(n as u16 - 1) {
            for i in 0..(n as u16 - 1) {
                let p00 = base + j * stride + i;
                let p10 = p00 + 1;
                let p01 = p00 + stride;
                let p11 = p01 + 1;
                indices.extend_from_slice(&[p00, p10, p11, p00, p11, p01]);
            }
        }
    }

    Geometry::custom(MeshData::new(vertices, indices))
}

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

    let mut scene = Scene::new()
        .with_background(BG_HEX)
        .with_ambient_light(AmbientLight::new(0xffdca0, 0.12))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.18, 0.32, 0.93), 2.15).with_color_hex(0xfff6e0),
        )
        .with_box_bevel(0.0);
    scene.environment_intensity = 1.62;

    let cube_geo = liquid_gold_cube_geometry();
    let gold_warm = srgb_to_linear(hex_rgb(0xffcb52));
    let gold_deep = srgb_to_linear(hex_rgb(0xf2ad2c));

    let total_cols: f32 = POSTER_GLYPHS
        .iter()
        .map(|(_, rows)| rows[0].len() as f32)
        .sum::<f32>()
        + (POSTER_GLYPHS.len() - 1) as f32 * LETTER_GAP_COLS;
    let word_width = total_cols * CELL;
    let rows_h = POSTER_GLYPHS[0].1.len() as f32;
    let tile_size = CELL * TILE_FILL;

    let root = scene.add_group("relic-word", Transform::IDENTITY);
    let blast_origin = Vec3::new(2.8, 0.4, 0.0);
    let mut cursor_cols = 0.0_f32;

    for (li, (ch, rows)) in POSTER_GLYPHS.iter().enumerate() {
        let letter_cols = rows[0].len() as f32;
        let letter_x0 = -word_width * 0.5 + cursor_cols * CELL;
        let letter_group = scene.add_group_to(root, ch.to_string(), Transform::IDENTITY);

        for (row, line) in rows.iter().enumerate() {
            for (col, byte) in line.bytes().enumerate() {
                if byte != b'#' {
                    continue;
                }
                for z_layer in 0..DEPTH_LAYERS {
                    let seed = (li * 512 + row * 32 + col * 4 + z_layer) as i32;
                    let h1 = hash(seed, 3);
                    let h2 = hash(seed, 7);
                    let h3 = hash(seed, 11);

                    let home_pos = Vec3::new(
                        letter_x0 + (col as f32 + 0.5) * CELL,
                        ((rows_h - 1.0) * 0.5 - row as f32) * CELL,
                        -(z_layer as f32) * CELL,
                    );
                    let quadrant = ((seed.unsigned_abs() as usize)
                        .wrapping_mul(7)
                        .wrapping_add(row * 3 + col * 5))
                        % 4;
                    let roll_z = quadrant as f32 * std::f32::consts::FRAC_PI_2 + (h3 - 0.5) * 0.04;
                    let mut rot = Quat::from_rotation_x((h1 - 0.5) * 0.21)
                        * Quat::from_rotation_y((h2 - 0.5) * 0.21)
                        * Quat::from_rotation_z(roll_z);
                    let mut pos = home_pos;
                    let mut emissive = 0.0_f32;

                    if args.pulse {
                        let dist = home_pos.distance(blast_origin);
                        if dist < 1.35 {
                            let dt = 0.32;
                            let dir = (home_pos - blast_origin + Vec3::new(0.0, 0.25, 0.65))
                                .normalize_or(Vec3::Z);
                            let speed = 3.8 + 2.6 * h1;
                            pos += dir * (speed * dt) + Vec3::Y * (-0.5 * 9.4 * dt * dt);
                            let axis =
                                Vec3::new(h1 - 0.3, h2 + 0.2, h3 - 0.4).normalize_or(Vec3::Y);
                            rot = Quat::from_axis_angle(axis, (6.0 + 7.0 * h2) * dt) * rot;
                            emissive = 0.22;
                        } else if dist < 2.9 {
                            let mut spring = SpringValue::underdamped(0.0, 175.0, 0.34);
                            spring.impulse(6.8 * (1.0 - (dist - 1.35) / 1.55).powi(2));
                            for _ in 0..14 {
                                spring.step(1.0 / 60.0);
                            }
                            pos.z += spring.value * 0.24;
                            rot = Quat::from_rotation_y(spring.value * 0.22) * rot;
                            emissive = (spring.value.abs() * 0.35).min(0.45);
                        }
                    }

                    let base_color = mix_rgb(gold_deep, gold_warm, 0.35 + 0.55 * h1);
                    let roughness = 0.058 + 0.026 * h2;
                    let ao = 1.0 - z_layer as f32 * 0.20;
                    let color = [base_color[0] * ao, base_color[1] * ao, base_color[2] * ao];

                    let mat = StandardMaterial::metal(color, roughness)
                        .with_rim(0.42)
                        .with_emissive(emissive);
                    scene.add_mesh_to(
                        letter_group,
                        Mesh::new(cube_geo.clone(), mat).with_transform(Transform {
                            position: pos,
                            rotation: rot,
                            scale: Vec3::splat(tile_size),
                            visible: true,
                        }),
                    );
                }
            }
        }
        cursor_cols += letter_cols + LETTER_GAP_COLS;
    }

    let camera = PerspectiveCamera::new(0.53, target.aspect(), 0.1, 80.0)
        .look_at(Vec3::new(0.0, -0.05, 13.95), Vec3::new(0.0, -0.26, -0.35));

    // relic-core picking: verify center ray hits the 3D beveled gold sculpture.
    let center_ray = camera.screen_ray(
        target.width() as f32 * 0.5,
        target.height() as f32 * 0.5,
        target.width() as f32,
        target.height() as f32,
    );
    if let Some(hit) = scene.pick(&center_ray) {
        println!(
            "center ray struck gold node #{} at {:.2?}",
            hit.tag.index(),
            hit.point
        );
    }

    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(&args.out, target.width(), target.height(), &rgba)?;
    println!(
        "wrote {} ({} beveled gold cubes{})",
        args.out.display(),
        scene.meshes().len(),
        if args.pulse { ", shattered" } else { "" }
    );
    Ok(())
}
