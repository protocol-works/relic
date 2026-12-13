//! Headless before/after of thin-surface translucency (`translucency`).
//!
//! The camera looks towards a low sun through the canopy of a tree, beside a paper screen with
//! a lamp behind it. The scene is rendered twice into one PNG:
//!
//! 1. left, opaque leaves and paper: lit from behind, they show only ambient light;
//! 2. right, the same materials with `StandardMaterial::with_translucency`: the leaves glow
//!    against the sun, the paper is lit by the lamp behind it, and the branch and the post
//!    between each light and its surface still cast their shadows on it.
//!
//! The canopy is one double-sided cutout `InstancedMesh`; the screen is a `Mesh` lit by a
//! shadow-casting `PointLight`.
//!
//! ```bash
//! cargo run -p relic-render --example translucency --release -- --out target/translucency.png
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CylinderGeometry, DirectionalLight, InstancedMesh, Mesh,
    PerspectiveCamera, PlaneGeometry, PointLight, Scene, StandardMaterial, Texture2D, Transform,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const PANEL_WIDTH: u32 = 640;
const PANEL_HEIGHT: u32 = 480;
/// Width in pixels of the dark separator between the panels.
const GAP: u32 = 6;
const LEAF_TEXTURE_SIZE: u32 = 128;

/// One pointed leaf with a darker midrib on a transparent ground.
fn leaf_texture() -> Texture2D {
    let size = LEAF_TEXTURE_SIZE as usize;
    let mut rgba = vec![0_u8; size * size * 4];
    for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let u = (i % size) as f32 / size as f32 - 0.5;
        let v = (i / size) as f32 / size as f32;
        // Half-width of the blade along its length: zero at the stem and at the tip.
        let half_width = 0.42 * (v * std::f32::consts::PI).sin().powf(0.7) * (1.0 - 0.35 * v);
        let inside = (half_width - u.abs()) * size as f32;
        let alpha = (inside * 0.5 + 0.5).clamp(0.0, 1.0);
        let rib = 1.0 - 0.35 * (-(u * 26.0).powi(2)).exp();
        *px = [
            (96.0 * rib) as u8,
            (178.0 * rib) as u8,
            (58.0 * rib) as u8,
            (alpha * 255.0) as u8,
        ];
    }
    Texture2D::from_rgba8(LEAF_TEXTURE_SIZE, LEAF_TEXTURE_SIZE, rgba)
}

/// A tree and a paper screen, each between the camera and a light. `translucency` is the share
/// of light the leaves and the paper let through.
fn backlit_scene(translucency: f32) -> Scene {
    // The sun sits low behind the tree, a little to the right.
    let towards_sun = Vec3::new(0.25, 0.42, -1.0);
    let mut scene = Scene::new()
        .with_background(0xcfe3f2)
        .with_ambient_light(AmbientLight::new(0xdfe9ff, 0.22))
        .with_directional_light(
            DirectionalLight::new(towards_sun, 2.0)
                .with_color_hex(0xfff0d0)
                .with_cast_shadow(true),
        );
    scene.add_point_light(
        PointLight::new(Vec3::new(3.1, 1.25, -1.5), 0xffd9a0, 3.0, 9.0).with_cast_shadow(true),
    );
    let bark = StandardMaterial::dielectric_hex(0x5a4636, 0.9).with_rim(0.0);
    scene.add(
        Mesh::new(
            PlaneGeometry::new(60.0, 60.0),
            StandardMaterial::dielectric_hex(0x70864f, 0.95).with_rim(0.0),
        )
        .with_cast_shadow(false),
    );

    // The tree: a trunk, a branch crossing the canopy on its sunny side, and the leaves.
    scene.add(Mesh::new(CylinderGeometry::new(0.14, 0.2, 2.4, 16), bark).with_xyz(-1.4, 1.2, 0.0));
    scene.add(
        Mesh::new(CylinderGeometry::new(0.09, 0.11, 3.4, 12), bark)
            .with_xyz(-1.3, 3.0, -0.9)
            .with_rotation(Quat::from_rotation_z(1.1)),
    );
    let leaves = scene.add_texture(leaf_texture());
    let leaf = StandardMaterial::dielectric([1.0, 1.0, 1.0], 0.6)
        .with_map(leaves)
        .with_alpha_cutoff(0.5)
        .with_alpha_to_coverage(true)
        .with_double_sided(true)
        .with_rim(0.0)
        .with_translucency(translucency, 0xd8f060);
    let upright = Quat::from_rotation_x(FRAC_PI_2);
    let canopy = (0..170_i32).map(|i| {
        let r = |channel: i32| hash(i, channel);
        // A point in a flattened ball around the top of the trunk.
        let (yaw, lift, radius) = (r(1) * TAU, r(2) * 2.0 - 1.0, r(3).cbrt() * 1.9);
        let ring = (1.0 - lift * lift).sqrt() * radius;
        let centre = Vec3::new(
            -1.4 + ring * yaw.cos(),
            3.1 + lift * radius * 0.7,
            ring * yaw.sin(),
        );
        Transform::from_translation(centre)
            .with_rotation(
                Quat::from_rotation_y(r(4) * TAU)
                    * Quat::from_rotation_x((r(5) - 0.5) * 1.6)
                    * upright,
            )
            .with_scale(Vec3::splat(0.45 + 0.3 * r(6)))
    });
    scene.add_instanced_mesh(InstancedMesh::from_transforms(
        PlaneGeometry::new(1.0, 1.0),
        leaf,
        canopy,
    ));

    // The paper screen, its frame, and a post between the lamp and the paper.
    let paper = StandardMaterial::dielectric_hex(0xf3ead8, 0.85)
        .with_double_sided(true)
        .with_rim(0.0)
        .with_translucency(translucency, 0xfff2dc);
    scene.add(
        Mesh::new(PlaneGeometry::new(2.4, 2.0), paper)
            .with_xyz(2.9, 1.25, 0.0)
            .with_rotation(Quat::from_rotation_y(-0.35) * upright),
    );
    scene.add(Mesh::new(BoxGeometry::new(0.12, 1.5, 0.12), bark).with_xyz(3.0, 0.75, -0.75));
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
    let mut out = PathBuf::from("target/translucency.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a path")?),
            "-h" | "--help" => {
                println!("translucency [--out PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let gpu = GpuContext::headless()?;
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, PANEL_WIDTH, PANEL_HEIGHT, formats);
    let camera = PerspectiveCamera::new(0.8, PANEL_WIDTH as f32 / PANEL_HEIGHT as f32, 0.1, 200.0)
        .look_at(Vec3::new(0.6, 1.5, 7.5), Vec3::new(0.6, 2.2, 0.0))
        .into_camera();

    let width = PANEL_WIDTH * 2 + GAP;
    let mut image = vec![0_u8; (width * PANEL_HEIGHT * 4) as usize];
    for px in image.as_chunks_mut::<4>().0 {
        *px = [0x0b, 0x0d, 0x12, 0xff];
    }
    for (panel, translucency) in [0.0, 0.65].into_iter().enumerate() {
        let mut renderer = Renderer::new(&gpu.device, formats);
        let scene = backlit_scene(translucency);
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
