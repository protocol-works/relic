//! Headless 3D Gaussian splat viewer (`splat_viewer`).
//!
//! Renders a splat cloud twice, side by side: on the left as the isotropic point preview
//! ([`GaussianSplatCloud::to_points`]), on the right through [`SplatPass`], which draws every
//! splat as the ellipse its covariance projects to. Both panels share one mesh scene, so the
//! right panel also shows splats depth-testing against ordinary geometry.
//!
//! With no file it builds a procedural cloud: a torus knot covered in thin surface-aligned
//! discs, and a burst of needle-shaped splats growing out of a gold sphere mesh.
//!
//! ```bash
//! cargo run -p relic-render --example splat_viewer --release -- --out out/splats.png
//! cargo run -p relic-render --example splat_viewer --release --features compute -- --out out/splats.png
//! cargo run -p relic-render --example splat_viewer --release -- capture.splat --out out/capture.png
//! ```
//!
//! `--sort cpu` forces the CPU radix sort when the GPU sort is available.

use std::error::Error;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::{Mat3, Quat, Vec3};
use relic_core::color::srgb_to_linear;
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, DirectionalLight, GaussianSplat, GaussianSplatCloud, Mesh,
    PerspectiveCamera, PointsMaterial, Scene, SphereGeometry, SplatDepthSorter, StandardMaterial,
    load_splats_from_path,
};
use relic_render::{
    GpuContext, OffscreenTarget, Renderer, SplatPass, SplatSortMode, TargetFormats, wgpu,
};

const BACKGROUND: u32 = 0x0b0d12;
const PANEL: (u32, u32) = (800, 600);
const GAP: u32 = 6;
/// Direction toward the key light, shared by the mesh scene and the colors baked into splats.
const LIGHT: Vec3 = Vec3::new(-0.55, 0.75, 0.45);

struct Args {
    file: Option<PathBuf>,
    out: PathBuf,
    sort: SplatSortMode,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args {
        file: None,
        out: PathBuf::from("out/splat_viewer.png"),
        sort: SplatSortMode::Auto,
    };
    let mut raw = std::env::args().skip(1);
    while let Some(arg) = raw.next() {
        match arg.as_str() {
            "--out" => args.out = PathBuf::from(raw.next().ok_or("--out needs a path")?),
            "--sort" => {
                args.sort = match raw.next().as_deref() {
                    Some("auto") => SplatSortMode::Auto,
                    Some("cpu") => SplatSortMode::Cpu,
                    other => return Err(format!("--sort takes auto or cpu, got {other:?}").into()),
                }
            }
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}").into()),
            path => args.file = Some(PathBuf::from(path)),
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

/// A saturated linear-RGB color `turns` of the way around the hue wheel.
fn hue(turns: f32, value: f32) -> [f32; 3] {
    let channel = |offset: f32| {
        let k = (offset + turns * 6.0).rem_euclid(6.0);
        value * (1.0 - k.min(4.0 - k).clamp(0.0, 1.0) * 0.85)
    };
    srgb_to_linear([channel(5.0), channel(3.0), channel(1.0)])
}

fn lit(color: [f32; 3], normal: Vec3) -> [f32; 3] {
    let diffuse = 0.22 + 0.78 * normal.dot(LIGHT.normalize()).max(0.0);
    color.map(|c| c * diffuse)
}

/// A (2, 3) torus knot whose tube surface is tiled with thin discs lying in the surface, the
/// way a trained capture represents a solid object.
fn knot_splats(center: Vec3, along: i32, around: i32) -> Vec<GaussianSplat> {
    const TUBE: f32 = 0.27;
    let curve = |t: f32| {
        let r = 2.0 + (3.0 * t).cos();
        Vec3::new(r * (2.0 * t).cos(), r * (2.0 * t).sin(), (3.0 * t).sin()) * 0.58
    };
    let mut splats = Vec::with_capacity((along * around) as usize);
    for i in 0..along {
        let t = (i as f32 + hash(i, 1) * 0.5) / along as f32 * TAU;
        let h = 1e-3;
        let (before, here, after) = (curve(t - h), curve(t), curve(t + h));
        let tangent = (after - before).normalize();
        let bend = after - 2.0 * here + before;
        let normal = (bend - tangent * bend.dot(tangent)).normalize();
        let binormal = tangent.cross(normal);
        let step = (after - before).length() / (2.0 * h) * TAU / along as f32;

        for j in 0..around {
            let index = i * around + j;
            let phi = (j as f32 + hash(index, 2)) / around as f32 * TAU;
            let out = normal * phi.cos() + binormal * phi.sin();
            // Around the tube, chosen so (tangent, ring, out) is right-handed.
            let ring = normal * phi.sin() - binormal * phi.cos();
            let rotation = Quat::from_mat3(&Mat3::from_cols(tangent, ring, out));
            let scale = Vec3::new(step * 0.8, TUBE * TAU / around as f32 * 0.75, 0.004);
            splats.push(
                GaussianSplat::new(center + here + out * TUBE, scale, rotation)
                    .with_color(lit(hue(t / TAU * 2.0, 1.0), out))
                    .with_opacity(0.92),
            );
        }
    }
    splats
}

/// Needle-shaped splats radiating from `center`, starting inside a sphere of `core` radius, with
/// a soft translucent glow around them.
fn burst_splats(center: Vec3, core: f32, needles: i32, glow: i32) -> Vec<GaussianSplat> {
    let direction = |i: i32, channel: i32| {
        // Uniform on the sphere.
        let z = hash(i, channel) * 2.0 - 1.0;
        let angle = hash(i, channel + 1) * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * angle.cos(), z, r * angle.sin())
    };
    let mut splats = Vec::with_capacity((needles + glow) as usize);
    for i in 0..needles {
        let out = direction(i, 20);
        let length = 0.35 + 0.4 * hash(i, 22);
        let rotation = Quat::from_rotation_arc(Vec3::X, out);
        // Three sigma reach just inside the core, where the sphere mesh hides the root.
        let position = center + out * (core + length * 0.75);
        let warm = hue(0.02 + 0.13 * hash(i, 23), 1.0);
        splats.push(
            GaussianSplat::new(position, Vec3::new(length * 0.28, 0.009, 0.009), rotation)
                .with_color(lit(warm, out).map(|c| c * 1.4))
                .with_opacity(0.85),
        );
    }
    for i in 0..glow {
        let out = direction(i, 30) * (core + 0.9 * hash(i, 32).powf(0.6));
        splats.push(
            GaussianSplat::new(center + out, Vec3::splat(0.16), Quat::IDENTITY)
                .with_color([0.35, 0.55, 1.0])
                .with_opacity(0.022),
        );
    }
    splats
}

fn studio() -> Scene {
    Scene::new()
        .with_background(BACKGROUND)
        .with_ambient_light(AmbientLight::new(0xffffff, 0.3))
        .with_directional_light(
            DirectionalLight::new(LIGHT, 2.2)
                .with_color_hex(0xfff1e0)
                .with_cast_shadow(true),
        )
}

/// The procedural cloud, the mesh scene it sits in, and a camera on both.
fn demo(aspect: f32) -> (GaussianSplatCloud, Scene, PerspectiveCamera) {
    let knot_at = Vec3::new(-2.0, 2.05, 0.0);
    let burst_at = Vec3::new(2.15, 1.75, 0.0);
    let mut splats = knot_splats(knot_at, 620, 44);
    splats.extend(burst_splats(burst_at, 0.5, 900, 260));

    let mut scene = studio();
    let floor = StandardMaterial::from_hex(0x30343c).with_roughness(0.85);
    scene.add_mesh(Mesh::new(BoxGeometry::new(14.0, 0.2, 9.0), floor).with_xyz(0.0, -0.1, 0.0));
    // Meshes in front of, inside, and behind the splats.
    scene.add_mesh(
        Mesh::new(SphereGeometry::new(0.5, 48), StandardMaterial::gold())
            .with_xyz(burst_at.x, burst_at.y, burst_at.z),
    );
    let clay = StandardMaterial::from_hex(0xd9a066).with_roughness(0.55);
    scene.add_mesh(Mesh::new(BoxGeometry::new(0.22, 2.9, 0.22), clay).with_xyz(-1.45, 1.45, 1.5));
    scene.add_mesh(Mesh::new(BoxGeometry::new(2.6, 1.1, 0.3), clay).with_xyz(-2.0, 0.55, -1.6));

    let camera = PerspectiveCamera::new(0.6, aspect, 0.1, 80.0)
        .look_at(Vec3::new(0.3, 2.9, 9.4), Vec3::new(0.05, 1.75, 0.0));
    (GaussianSplatCloud::from_splats(splats), scene, camera)
}

fn from_file(
    path: &Path,
    aspect: f32,
) -> Result<(GaussianSplatCloud, Scene, PerspectiveCamera), Box<dyn Error>> {
    let cloud = load_splats_from_path(path)?;
    let bounds = cloud.aabb().ok_or("the file has no splats")?;
    let center = (bounds.min + bounds.max) * 0.5;
    let radius = ((bounds.max - bounds.min).length() * 0.5).max(1e-3);
    let eye = center + Vec3::new(0.55, 0.4, 1.0).normalize() * radius * 2.6;
    let camera =
        PerspectiveCamera::new(0.6, aspect, radius * 0.02, radius * 12.0).look_at(eye, center);
    Ok((cloud, studio(), camera))
}

fn headless() -> Result<GpuContext, relic_render::RenderError> {
    // The compute context asks for the adapter's full limits instead of the downlevel ones.
    #[cfg(feature = "compute")]
    {
        GpuContext::headless_compute()
    }
    #[cfg(not(feature = "compute"))]
    {
        GpuContext::headless()
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let gpu = headless()?;
    let target = OffscreenTarget::new(&gpu.device, PANEL.0, PANEL.1, TargetFormats::default());
    let aspect = target.aspect();
    let (cloud, scene, camera) = match &args.file {
        Some(path) => from_file(path, aspect)?,
        None => demo(aspect),
    };
    let mut renderer = Renderer::new(&gpu.device, target.formats());

    // Left: one camera-facing disc per splat, sized by its mean scale.
    let mut preview = scene.clone();
    let mut sorter = SplatDepthSorter::new();
    let order = sorter.sort(&cloud, &camera.view_matrix());
    let far_to_near =
        GaussianSplatCloud::from_splats(order.iter().map(|&i| cloud.splats[i as usize]).collect());
    preview.add_points(far_to_near.to_points(PointsMaterial::new([1.0; 3], 1.0)));
    renderer.render(&gpu.device, &gpu.queue, &preview, &camera, &target);
    let left = target.read_rgba(&gpu.device, &gpu.queue)?;

    // Right: the splat pass, drawn inside the renderer's own pass after the meshes.
    let pass = SplatPass::new(&gpu.device, target.formats());
    let uploading = Instant::now();
    let mut mesh = pass
        .upload(&gpu.device, &gpu.queue, &cloud)?
        .with_sort_mode(args.sort);
    // Flush the upload so the sort is timed on its own.
    gpu.queue.submit([]);
    gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    let uploaded = uploading.elapsed();

    // Sort in its own submission and wait for it, so the time includes the GPU's work.
    let viewport = [PANEL.0 as f32, PANEL.1 as f32];
    let sorting = Instant::now();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let sort = pass.prepare(&gpu.queue, &mut encoder, &mut mesh, &camera, viewport);
    gpu.queue.submit([encoder.finish()]);
    gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    let first_sort = sorting.elapsed();

    // A second view, now that pipelines and buffers are warm, then back to the real one.
    let mut sorted = first_sort;
    for eye in [camera.eye + Vec3::new(0.7, 0.2, -0.4), camera.eye] {
        let turned = camera.look_at(eye, camera.target);
        let sorting = Instant::now();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pass.prepare(&gpu.queue, &mut encoder, &mut mesh, &turned, viewport);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        sorted = sorted.min(sorting.elapsed());
    }

    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    pass.prepare(&gpu.queue, &mut encoder, &mut mesh, &camera, viewport);
    renderer.encode_into_with_custom_draws(
        &gpu.device,
        &gpu.queue,
        &mut encoder,
        &scene,
        &camera,
        &target,
        |renderer, frame| {
            pass.draw(frame, &mesh);
            renderer.add_external_stats(1, mesh.len() as u64 * 2, 0);
        },
    );
    gpu.queue.submit([encoder.finish()]);
    let right = target.read_rgba(&gpu.device, &gpu.queue)?;

    let width = PANEL.0 * 2 + GAP;
    let row_bytes = target.width() as usize * 4;
    let mut sheet = vec![255u8; (width * PANEL.1 * 4) as usize];
    for (panel, rgba) in [left, right].iter().enumerate() {
        let x = panel as u32 * (PANEL.0 + GAP);
        for (row, pixels) in rgba.chunks_exact(row_bytes).enumerate() {
            let at = (row as u32 * width + x) as usize * 4;
            sheet[at..at + pixels.len()].copy_from_slice(pixels);
        }
    }
    write_png(&args.out, width, PANEL.1, &sheet)?;

    println!("{} splats (mesh capacity {})", mesh.len(), pass.capacity());
    println!("upload   {:>8.2} ms (once)", uploaded.as_secs_f64() * 1e3);
    println!(
        "sort     {:>8.2} ms ({sort:?}, first {:.2} ms; only when the order can change)",
        sorted.as_secs_f64() * 1e3,
        first_sort.as_secs_f64() * 1e3
    );
    println!("wrote {}", args.out.display());
    Ok(())
}
