//! Headless `.ply` / `.splat` viewer (`ply_viewer`).
//!
//! With a file argument it renders that file: a `.ply` with faces as a lit mesh, a `.ply` without
//! faces as a point cloud, and a 3D Gaussian Splatting `.ply` or `.splat` as depth-sorted soft
//! discs (Relic's isotropic splat preview).
//!
//! Without one it builds three assets in memory, serializes each in a different encoding, reads
//! them back through the loaders, and renders the results side by side:
//!
//! 1. an ASCII `.ply` mesh with quad faces and no normals,
//! 2. a big-endian binary `.ply` point cloud with per-point colors,
//! 3. a `.splat` Gaussian splat cloud.
//!
//! ```bash
//! cargo run -p relic-render --example ply_viewer --release -- --out out/ply_viewer.png
//! cargo run -p relic-render --example ply_viewer --release -- scan.ply --out out/scan.png
//! cargo run -p relic-render --example ply_viewer --release -- --export out/ply
//! ```

use std::error::Error;
use std::f32::consts::{PI, TAU};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use relic_core::color::srgb_to_linear;
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, GaussianSplat, GaussianSplatCloud, Mesh,
    PerspectiveCamera, PlyAsset, PlyError, PlyFormat, PointsMaterial, Scene, SplatDepthSorter,
    StandardMaterial, parse_ply, parse_ply_header, parse_ply_splats, parse_splat,
};
use relic_render::{GpuContext, OffscreenTarget, Renderer, TargetFormats};

const BACKGROUND: u32 = 0x0b0d12;
const WIDTH: u32 = 1440;
const HEIGHT: u32 = 720;

struct Args {
    input: Option<PathBuf>,
    out: PathBuf,
    export: Option<PathBuf>,
    point_size: Option<f32>,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        input: None,
        out: PathBuf::from("out/ply_viewer.png"),
        export: None,
        point_size: None,
    };
    let mut raw = std::env::args().skip(1);
    while let Some(arg) = raw.next() {
        let mut value = |flag: &str| raw.next().ok_or(format!("{flag} needs a value"));
        match arg.as_str() {
            "--out" => args.out = PathBuf::from(value("--out")?),
            "--export" => args.export = Some(PathBuf::from(value("--export")?)),
            "--point-size" => args.point_size = Some(value("--point-size")?.parse()?),
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}").into()),
            path => args.input = Some(PathBuf::from(path)),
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

/// Linear RGB for a hue in turns at full saturation and the given value.
fn hue(turns: f32, value: f32) -> [f32; 3] {
    let channel = |offset: f32| {
        let k = (offset + turns * 6.0).rem_euclid(6.0);
        value * (1.0 - k.min(4.0 - k).clamp(0.0, 1.0) * 0.85)
    };
    srgb_to_linear([channel(5.0), channel(3.0), channel(1.0)])
}

/// An ASCII `.ply` of a lumpy sphere: shared vertices, triangle fans at the poles, quads between
/// the rings, and no normals, so the loader has to triangulate and shade it.
fn blob_ply_text(stacks: u32, slices: u32) -> String {
    let radius = |theta: f32, phi: f32| {
        // The bumps fade toward the poles, where every slice meets in one vertex.
        1.0 + theta.sin().powi(2) * (0.2 * (5.0 * phi).sin() * (4.0 * theta).sin() + 0.06)
    };
    let ring_vertex = |stack: u32, slice: u32| 1 + (stack - 1) * slices + slice % slices;
    let last = 1 + (stacks - 1) * slices;

    let mut vertices = format!("0 {} 0\n", radius(0.0, 0.0));
    #[expect(
        clippy::let_underscore_must_use,
        reason = "fmt::Write on String is infallible"
    )]
    {
        for stack in 1..stacks {
            let theta = PI * stack as f32 / stacks as f32;
            for slice in 0..slices {
                let phi = TAU * slice as f32 / slices as f32;
                let p = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ) * radius(theta, phi);
                let _ = writeln!(vertices, "{} {} {}", p.x, p.y, p.z);
            }
        }
        let _ = writeln!(vertices, "0 {} 0", -radius(PI, 0.0));
    }

    let mut faces = String::new();
    let mut face_count = 0;
    #[expect(
        clippy::let_underscore_must_use,
        reason = "fmt::Write on String is infallible"
    )]
    for slice in 0..slices {
        let (top_a, top_b) = (ring_vertex(1, slice), ring_vertex(1, slice + 1));
        let _ = writeln!(faces, "3 0 {top_b} {top_a}");
        for stack in 1..stacks - 1 {
            let (a, b) = (ring_vertex(stack, slice), ring_vertex(stack, slice + 1));
            let (c, d) = (
                ring_vertex(stack + 1, slice + 1),
                ring_vertex(stack + 1, slice),
            );
            let _ = writeln!(faces, "4 {a} {b} {c} {d}");
        }
        let (low_a, low_b) = (
            ring_vertex(stacks - 1, slice),
            ring_vertex(stacks - 1, slice + 1),
        );
        let _ = writeln!(faces, "3 {last} {low_a} {low_b}");
        face_count += stacks;
    }

    format!(
        "ply\nformat ascii 1.0\ncomment lumpy sphere written by the ply_viewer example\n\
         element vertex {}\nproperty float x\nproperty float y\nproperty float z\n\
         element face {face_count}\nproperty list uchar int vertex_indices\nend_header\n\
         {vertices}{faces}",
        last + 1
    )
}

/// A colored point cloud hugging a (2, 3) torus knot.
fn knot_cloud(count: i32) -> PlyAsset {
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    for i in 0..count {
        let t = hash(i, 11);
        let angle = TAU * t;
        let ring = 1.0 + 0.42 * (3.0 * angle).cos();
        let center = Vec3::new(
            ring * (2.0 * angle).cos(),
            0.42 * (3.0 * angle).sin(),
            ring * (2.0 * angle).sin(),
        );
        // Scatter inside a thin tube, denser toward its axis.
        let direction = Vec3::new(hash(i, 12), hash(i, 13), hash(i, 14)) * 2.0 - 1.0;
        let offset = direction.normalize_or_zero() * 0.17 * hash(i, 15).sqrt();
        positions.push(center + offset);
        let [r, g, b] = hue(t, 0.55 + 0.45 * hash(i, 16));
        colors.push([r, g, b, 1.0]);
    }
    PlyAsset::from_positions(positions).with_colors(colors)
}

/// A two-armed spiral of flat, tilted Gaussians with a warm bulge and blue arms.
fn galaxy_splats(count: i32) -> GaussianSplatCloud {
    let tilt = Quat::from_rotation_x(-0.62) * Quat::from_rotation_z(0.22);
    let warm = [1.0, 0.74, 0.42];
    let cool = [0.36, 0.56, 1.0];
    let splats = (0..count)
        .map(|i| {
            let radial = hash(i, 21).powf(0.75);
            let arm = if hash(i, 22) < 0.5 { 0.0 } else { PI };
            // Summed hashes approximate a bell curve: most splats sit near the arm's spine.
            let spread = hash(i, 23) + hash(i, 27) + hash(i, 28) - 1.5;
            let angle = arm + 3.6 * radial + spread * (1.5 - radial);
            let thickness = 0.26 * (1.0 - radial).powi(2) + 0.03;
            let height = (hash(i, 24) + hash(i, 29) - 1.0) * thickness;
            let distance = 0.05 + 1.45 * radial;
            let position = Vec3::new(angle.cos() * distance, height, angle.sin() * distance);
            let mix = (radial * 1.6).min(1.0);
            let color = srgb_to_linear([0, 1, 2].map(|c| warm[c] + (cool[c] - warm[c]) * mix));
            let size = 0.008 + 0.018 * hash(i, 25);
            GaussianSplat::new(
                tilt * position,
                Vec3::new(size, size * 0.35, size),
                tilt * Quat::from_rotation_y(angle),
            )
            .with_color(color)
            .with_opacity(0.03 + 0.11 * hash(i, 26))
        })
        .collect();
    GaussianSplatCloud::from_splats(splats)
}

/// Reorders `cloud` farthest-first for `camera`, so alpha blending composites correctly.
fn sorted_for(cloud: &GaussianSplatCloud, camera: &PerspectiveCamera) -> GaussianSplatCloud {
    let mut sorter = SplatDepthSorter::new();
    let order = sorter.sort(cloud, &camera.view_matrix());
    GaussianSplatCloud::from_splats(order.iter().map(|&i| cloud.splats[i as usize]).collect())
}

fn studio() -> Scene {
    Scene::new()
        .with_background(BACKGROUND)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.75, 0.45), 2.2)
                .with_color_hex(0xfff1e0)
                .with_cast_shadow(true),
        )
}

fn clay() -> StandardMaterial {
    StandardMaterial::from_hex(0xd9a066)
        .with_metallic(0.0)
        .with_roughness(0.55)
}

/// Builds the three demo assets, round-trips each through its file format, and lays them out.
fn demo_scene(camera: &PerspectiveCamera, export: Option<&Path>) -> Result<Scene, Box<dyn Error>> {
    let blob_bytes = blob_ply_text(72, 144).into_bytes();
    let knot_bytes = knot_cloud(90_000).to_bytes(PlyFormat::BinaryBigEndian);
    let galaxy = galaxy_splats(60_000);
    let splat_bytes = galaxy.to_splat_bytes();
    if let Some(dir) = export {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("blob_ascii.ply"), &blob_bytes)?;
        std::fs::write(dir.join("knot_big_endian.ply"), &knot_bytes)?;
        std::fs::write(dir.join("galaxy.splat"), &splat_bytes)?;
        std::fs::write(dir.join("galaxy_3dgs.ply"), galaxy.to_ply_bytes())?;
        println!("exported 4 files to {}", dir.display());
    }

    let mut scene = studio();
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::new(13.0, 0.1, 5.0),
            StandardMaterial::from_hex(0x2a2f3a).with_roughness(0.9),
        )
        .with_xyz(0.0, -0.05, 0.0),
    );

    let blob = parse_ply(&blob_bytes)?;
    for mesh in blob.to_meshes() {
        scene.add_mesh(Mesh::new(mesh.into(), clay()).with_xyz(-3.5, 1.3, 0.0));
    }
    println!(
        "mesh    ascii .ply           {:>9} bytes  {} vertices, {} triangles",
        blob_bytes.len(),
        blob.positions.len(),
        blob.triangle_count()
    );

    let knot = parse_ply(&knot_bytes)?;
    let material = PointsMaterial::new([1.0; 3], 0.022).with_depth_write(true);
    scene.add_points(
        knot.to_points(material)
            .with_position(Vec3::new(0.0, 1.45, 0.0)),
    );
    println!(
        "points  binary_big_endian    {:>9} bytes  {} points with colors",
        knot_bytes.len(),
        knot.positions.len()
    );

    let mut splats = parse_splat(&splat_bytes)?;
    let offset = Vec3::new(3.5, 1.45, 0.0);
    for splat in &mut splats.splats {
        splat.position += offset;
    }
    let splats = sorted_for(&splats, camera);
    scene.add_points(splats.to_points(PointsMaterial::new([1.0; 3], 1.0)));
    println!(
        "splats  .splat               {:>9} bytes  {} Gaussians, depth-sorted",
        splat_bytes.len(),
        splats.len()
    );
    Ok(scene)
}

/// Loads `path` as whatever it contains and frames it.
fn file_scene(
    path: &Path,
    point_size: Option<f32>,
    aspect: f32,
) -> Result<(Scene, PerspectiveCamera), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    // Anything without the PLY magic line is taken as `.splat` records.
    let header = match parse_ply_header(&bytes) {
        Err(PlyError::InvalidMagic) => None,
        header => Some(header?),
    };
    let is_ply = header.is_some();
    let is_splat = header.is_none_or(|header| header.is_gaussian_splat());
    let mut scene = studio();

    if is_splat {
        let cloud = if is_ply {
            parse_ply_splats(&bytes)?
        } else {
            parse_splat(&bytes)?
        };
        let aabb = cloud.aabb().ok_or("the file has no splats")?;
        let camera = frame(aabb.center(), aabb.half_extents().length(), aspect);
        let cloud = sorted_for(&cloud, &camera);
        let material = PointsMaterial::new([1.0; 3], point_size.unwrap_or(1.0));
        scene.add_points(cloud.to_points(material));
        println!("{}: {} Gaussian splats", path.display(), cloud.len());
        return Ok((scene, camera));
    }

    let ply = parse_ply(&bytes)?;
    let aabb = ply.aabb().ok_or("the file has no vertices")?;
    let radius = aabb.half_extents().length();
    let meshes = ply.to_meshes();
    if meshes.is_empty() {
        let size = point_size.unwrap_or(radius * 0.006);
        let material = PointsMaterial::new([1.0; 3], size).with_depth_write(true);
        scene.add_points(ply.to_points(material));
    }
    for mesh in meshes {
        scene.add_mesh(Mesh::new(mesh.into(), clay()));
    }
    println!(
        "{}: {} vertices, {} triangles ({})",
        path.display(),
        ply.positions.len(),
        ply.triangle_count(),
        ply.header.format.name()
    );
    Ok((scene, frame(aabb.center(), radius, aspect)))
}

/// A camera that sees a sphere of `radius` around `center` from the front right.
fn frame(center: Vec3, radius: f32, aspect: f32) -> PerspectiveCamera {
    let radius = radius.max(1e-3);
    let eye = center + Vec3::new(0.55, 0.4, 1.0).normalize() * radius * 3.1;
    PerspectiveCamera::new(0.6, aspect, radius * 0.02, radius * 12.0).look_at(eye, center)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let gpu = GpuContext::headless()?;
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, TargetFormats::default());
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    let (scene, camera) = match &args.input {
        Some(path) => file_scene(path, args.point_size, target.aspect())?,
        None => {
            let camera = PerspectiveCamera::new(0.5, target.aspect(), 0.1, 100.0)
                .look_at(Vec3::new(0.0, 3.7, 11.6), Vec3::new(0.0, 1.05, 0.0));
            (demo_scene(&camera, args.export.as_deref())?, camera)
        }
    };

    renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
    let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    write_png(&args.out, target.width(), target.height(), &rgba)?;
    println!("wrote {}", args.out.display());
    Ok(())
}
