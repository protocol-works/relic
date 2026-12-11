//! Headless tour of the three camera rigs (`camera_rigs`).
//!
//! Renders one small town three times, side by side, each through a different rig driven by a
//! scripted input sequence at 60 Hz:
//!
//! 1. [`MapControls`] — a ground drag, a cursor-anchored zoom, then a turn.
//! 2. [`ArcballControls`] — a ball drag over the top of the landmark, then a roll.
//! 3. [`FlyControls`] — a banking low pass down the main street.
//!
//! `--at SECONDS` picks how far into the script the frame is taken, so two runs show motion:
//!
//! ```bash
//! cargo run -p relic-render --example camera_rigs --release -- --out out/rigs_t0.png --at 0
//! cargo run -p relic-render --example camera_rigs --release -- --out out/rigs_t3.png --at 3
//! ```

use std::error::Error;
use std::path::{Path, PathBuf};

use glam::{Vec2, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, Camera, CylinderGeometry, DirectionalLight, Fog, Mesh, Scene,
    SphereGeometry, StandardMaterial, TorusGeometry,
};
use relic_physics::{
    ArcballControls, FlyControls, FlyInput, MapControls, PointerButton, PointerEvent,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const PANEL: (u32, u32) = (640, 480);
const GAP: u32 = 6;
const BACKGROUND: u32 = 0x9fb4c8;
const STEP: f32 = 1.0 / 60.0;

struct Args {
    out: PathBuf,
    at: f32,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        out: PathBuf::from("out/camera_rigs.png"),
        at: 3.0,
    };
    let mut raw = std::env::args().skip(1);
    while let Some(flag) = raw.next() {
        let value = raw.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--out" => args.out = PathBuf::from(value),
            "--at" => args.at = value.parse()?,
            other => return Err(format!("unknown flag {other}").into()),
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

/// A grid of blocks around a plaza with a landmark, plus colored pylons at the compass points so
/// heading and roll are easy to read in a still frame.
fn town() -> Scene {
    let mut scene = Scene::new()
        .with_background(BACKGROUND)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.42))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.5, 0.8, 0.35), 2.3)
                .with_color_hex(0xfff2df)
                .with_cast_shadow(true),
        )
        .with_fog(Fog::new(BACKGROUND, 45.0, 120.0));

    let ground = StandardMaterial::from_hex(0x4f5a52).with_roughness(0.95);
    scene.add_mesh(Mesh::new(BoxGeometry::new(120.0, 0.2, 120.0), ground).with_xyz(0.0, -0.1, 0.0));
    let street = StandardMaterial::from_hex(0x2f3338).with_roughness(0.9);
    scene.add_mesh(Mesh::new(BoxGeometry::new(4.0, 0.04, 120.0), street).with_xyz(0.0, 0.02, 0.0));
    scene.add_mesh(Mesh::new(BoxGeometry::new(120.0, 0.04, 4.0), street).with_xyz(0.0, 0.02, 0.0));

    let palette = [0xd8c7a8, 0xb9c4cf, 0xc98f6b, 0x8fa3ad, 0xe3d9c6, 0xa9b68f];
    let mut index = 0;
    for gx in -5i32..=5 {
        for gz in -5i32..=5 {
            index += 1;
            // Keep the streets and the plaza clear.
            if gx == 0 || gz == 0 || (gx.abs() <= 1 && gz.abs() <= 1) {
                continue;
            }
            let height = 1.5 + 7.5 * hash(index, 3).powi(2);
            let footprint = 3.2 + 1.6 * hash(index, 4);
            let color = palette[(hash(index, 5) * palette.len() as f32) as usize % palette.len()];
            let material = StandardMaterial::from_hex(color).with_roughness(0.8);
            scene.add_mesh(
                Mesh::new(BoxGeometry::new(footprint, height, footprint), material).with_xyz(
                    gx as f32 * 7.0,
                    height * 0.5,
                    gz as f32 * 7.0,
                ),
            );
        }
    }

    // Plaza landmark: a pedestal, a gold ring, and a red sphere.
    let stone = StandardMaterial::from_hex(0xd9d4cc).with_roughness(0.6);
    scene.add_mesh(
        Mesh::new(CylinderGeometry::new(1.6, 2.0, 1.0, 32), stone).with_xyz(0.0, 0.5, 0.0),
    );
    scene.add_mesh(
        Mesh::new(
            TorusGeometry::new(1.5, 0.22, 20, 64),
            StandardMaterial::gold(),
        )
        .with_xyz(0.0, 3.0, 0.0),
    );
    let red = StandardMaterial::from_hex(0xc8352b).with_roughness(0.35);
    scene.add_mesh(Mesh::new(SphereGeometry::new(0.75, 32), red).with_xyz(0.0, 3.0, 0.0));

    for (position, color) in [
        (Vec3::new(0.0, 0.0, -12.0), 0x2f6fe0),
        (Vec3::new(12.0, 0.0, 0.0), 0x2fae5a),
        (Vec3::new(0.0, 0.0, 12.0), 0xe0a52f),
        (Vec3::new(-12.0, 0.0, 0.0), 0xb04fd0),
    ] {
        let material = StandardMaterial::from_hex(color).with_roughness(0.5);
        scene.add_mesh(
            Mesh::new(CylinderGeometry::new(0.35, 0.35, 4.0, 20), material)
                .with_xyz(position.x, 2.0, position.z),
        );
    }
    scene
}

/// A pointer position eased from `from` to `to` over `span` seconds starting at `start`.
fn glide(time: f32, start: f32, span: f32, from: Vec2, to: Vec2) -> Vec2 {
    let t = ((time - start) / span).clamp(0.0, 1.0);
    from.lerp(to, t * t * (3.0 - 2.0 * t))
}

/// Whether the fixed-step frame at `time` is the first one at or after `moment`.
fn reaches(time: f32, moment: f32) -> bool {
    time >= moment && time - STEP < moment
}

fn drive_map(map: &mut MapControls, time: f32, viewport: Vec2) {
    // 0.0–1.0 s: drag the ground down and to the right.
    let (from, to) = (Vec2::new(250.0, 250.0), Vec2::new(410.0, 330.0));
    if reaches(time, 0.0) {
        let press = PointerEvent::Press {
            button: PointerButton::Primary,
            cursor: from,
        };
        map.pointer(press, viewport);
    }
    if time < 1.0 {
        let cursor = glide(time, 0.0, 1.0, from, to);
        map.pointer(PointerEvent::Move { cursor }, viewport);
    }
    if reaches(time, 1.0) {
        map.pointer(PointerEvent::Release, viewport);
    }
    // 1.0–1.4 s: four wheel ticks with the cursor near the landmark.
    for tick in 0..4 {
        if reaches(time, 1.0 + 0.1 * tick as f32) {
            map.zoom_at(Vec2::new(480.0, 300.0), viewport, 0.9);
        }
    }
    // 1.7–2.7 s: turn and tilt with the secondary button.
    let (from, to) = (Vec2::new(320.0, 240.0), Vec2::new(150.0, 300.0));
    if reaches(time, 1.7) {
        let press = PointerEvent::Press {
            button: PointerButton::Secondary,
            cursor: from,
        };
        map.pointer(press, viewport);
    }
    if (1.7..2.7).contains(&time) {
        let cursor = glide(time, 1.7, 1.0, from, to);
        map.pointer(PointerEvent::Move { cursor }, viewport);
    }
    if reaches(time, 2.7) {
        map.pointer(PointerEvent::Release, viewport);
    }
}

fn drive_arcball(arcball: &mut ArcballControls, time: f32, viewport: Vec2) {
    // 0.0–1.4 s: pull the ball down and across, taking the camera up over the landmark.
    let (from, to) = (Vec2::new(320.0, 200.0), Vec2::new(200.0, 420.0));
    if reaches(time, 0.0) {
        let press = PointerEvent::Press {
            button: PointerButton::Primary,
            cursor: from,
        };
        arcball.pointer(press, viewport);
    }
    if time < 1.4 {
        let cursor = glide(time, 0.0, 1.4, from, to);
        arcball.pointer(PointerEvent::Move { cursor }, viewport);
    }
    if reaches(time, 1.4) {
        arcball.pointer(PointerEvent::Release, viewport);
    }
    // 1.5–2.5 s: roll the horizon, something an orbit camera cannot do.
    if (1.5..2.5).contains(&time) {
        arcball.roll_by(0.55 * STEP);
    }
    if (2.0..3.0).contains(&time) {
        arcball.zoom_by(0.995);
    }
}

fn fly_input(time: f32) -> FlyInput {
    // Late in the pass, climb a little and bank into a gentle right-hand turn around the plaza.
    let turning = (2.0..2.8).contains(&time);
    let banking = (1.9..2.6).contains(&time);
    FlyInput {
        thrust: Vec3::new(0.0, if time > 1.8 { 0.2 } else { 0.0 }, 1.0),
        look: Vec2::new(if turning { 1.5 } else { 0.0 }, 0.0),
        roll: if banking { 0.45 } else { 0.0 },
        boost: false,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, PANEL.0, PANEL.1, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let scene = town();
    let viewport = Vec2::new(PANEL.0 as f32, PANEL.1 as f32);
    let aspect = target.aspect();

    let mut map = MapControls::new(Vec3::ZERO, 46.0).with_yaw_pitch(0.0, 1.05);
    let mut arcball = ArcballControls::new(Vec3::new(0.0, 3.0, 0.0), 13.0).with_yaw_pitch(0.5, 0.2);
    let mut fly =
        FlyControls::new(Vec3::new(1.0, 2.2, 40.0), Vec3::new(0.0, 2.6, 0.0)).with_speed(9.0);

    let frames = (args.at.max(0.0) / STEP).round() as u32;
    for frame in 0..frames {
        let time = frame as f32 * STEP;
        drive_map(&mut map, time, viewport);
        drive_arcball(&mut arcball, time, viewport);
        map.step(STEP);
        arcball.step(STEP);
        fly.step(&fly_input(time), STEP);
    }

    let cameras: [(&str, Camera, bool); 3] = [
        ("MapControls", map.camera(aspect), map.is_settled(1e-3)),
        (
            "ArcballControls",
            arcball.camera(aspect),
            arcball.is_settled(1e-3),
        ),
        ("FlyControls", fly.camera(aspect), fly.is_settled(1e-3)),
    ];

    let width = PANEL.0 * 3 + GAP * 2;
    let row_bytes = target.width() as usize * 4;
    let mut sheet = vec![255u8; (width * PANEL.1 * 4) as usize];
    for (panel, (name, camera, settled)) in cameras.iter().enumerate() {
        renderer.render(&gpu.device, &gpu.queue, &scene, camera, &target);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
        let left = panel as u32 * (PANEL.0 + GAP);
        for (row, pixels) in rgba.chunks_exact(row_bytes).enumerate() {
            let at = (row as u32 * width + left) as usize * 4;
            sheet[at..at + pixels.len()].copy_from_slice(pixels);
        }
        println!(
            "{name:<16} eye ({:>6.2}, {:>6.2}, {:>6.2})  up ({:>5.2}, {:>5.2}, {:>5.2})  {}",
            camera.eye.x,
            camera.eye.y,
            camera.eye.z,
            camera.up.x,
            camera.up.y,
            camera.up.z,
            if *settled { "at rest" } else { "moving" }
        );
    }
    write_png(&args.out, width, PANEL.1, &sheet)?;
    println!("wrote {} at t = {:.2}s", args.out.display(), args.at);
    Ok(())
}
