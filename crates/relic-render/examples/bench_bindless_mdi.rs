//! Paired `--release` Apple Silicon Metal / Vulkan / DX12 benchmark comparing Relic's portable
//! per-material opaque draw path (`Features::empty()`) against the opt-in bindless texture-array +
//! single-call `multi_draw_indexed_indirect(_count)` fast path (`Renderer::with_bindless_opaque`).
//!
//! Run:
//!   `cargo run -p relic-render --example bench_bindless_mdi --release`

#![forbid(unsafe_code)]

use std::error::Error;
use std::time::Instant;

use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    Geometry, HemisphereLight, Mesh, NodeId, PerspectiveCamera, PlaneGeometry, PointLight, Scene,
    SphereGeometry, StandardMaterial, Texture2D, TorusGeometry, Transform, box_mesh,
};
use relic_render::{
    GpuContext, GpuContextOptions, OffscreenTarget, RenderStats, Renderer, TargetFormats,
    supports_bindless_textures, wgpu,
};

const WIDTH: u32 = 2560;
const HEIGHT: u32 = 1440;
const WARMUP_FRAMES: usize = 16;
const SAMPLE_FRAMES: usize = 60;

#[derive(Clone, Copy, Debug)]
struct TimingStats {
    median: f64,
    mean: f64,
    p90: f64,
    min: f64,
}

impl TimingStats {
    fn from_samples(raw: &[f64]) -> Self {
        if raw.is_empty() {
            return Self {
                median: 0.0,
                mean: 0.0,
                p90: 0.0,
                min: 0.0,
            };
        }
        let mut sorted = raw.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = if n.is_multiple_of(2) {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        } else {
            sorted[n / 2]
        };
        let mean = sorted.iter().sum::<f64>() / (n as f64);
        let p90 = sorted[((n - 1) * 90) / 100];
        Self {
            median,
            mean,
            p90,
            min: sorted[0],
        }
    }
}

struct BenchResult {
    cpu_submit_ms: TimingStats,
    total_frame_ms: TimingStats,
    stats: RenderStats,
}

fn build_multi_texture_scene(mesh_count: usize, texture_count: usize) -> (Scene, Vec<NodeId>) {
    let mut scene = Scene::new()
        .with_background(0x080b12)
        .with_ambient_light(AmbientLight::new(0xdbeafe, 0.24))
        .with_hemisphere_light(HemisphereLight::new(0xc7d2fe, 0x1e1b18, 0.30))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.45, 0.85, 0.35), 1.65)
                .with_color_hex(0xfff3df)
                .with_cast_shadow(false),
        );
    scene.add_point_light(PointLight::new(
        Vec3::new(0.0, 8.0, 10.0),
        0x93c5fd,
        4.0,
        48.0,
    ));

    let mut textures = Vec::with_capacity(texture_count);
    for t in 0..texture_count {
        let r = (60.0 + 190.0 * hash(t as i32, 1)) as u32;
        let g = (55.0 + 195.0 * hash(t as i32, 2)) as u32;
        let b = (65.0 + 185.0 * hash(t as i32, 3)) as u32;
        let primary = (r << 16) | (g << 8) | b;
        let secondary = ((primary >> 1) & 0x7f7f7f) ^ 0x1c2230;
        let cells = 2 + (t as u32 % 4) * 2;
        textures.push(scene.add_texture(Texture2D::checkerboard(64, cells, primary, secondary)));
    }

    let geometries: [Geometry; 8] = [
        BoxGeometry::new(0.76, 0.82, 0.76),
        SphereGeometry::new(0.46, 20),
        CylinderGeometry::uniform(0.40, 0.84, 20),
        TorusGeometry::new(0.34, 0.14, 14, 26),
        ConeGeometry::new(0.42, 0.88, 20),
        CapsuleGeometry::new(0.24, 0.42, 6, 16),
        PlaneGeometry::new(0.78, 0.78),
        Geometry::custom(box_mesh(Vec3::new(0.70, 0.90, 0.70))),
    ];

    let cols = (mesh_count as f32).sqrt().ceil().max(1.0) as usize;
    let rows = mesh_count.div_ceil(cols);
    let pitch_x = 1.25;
    let pitch_y = 1.05;

    let mut nodes = Vec::with_capacity(mesh_count);
    for i in 0..mesh_count {
        let col = (i % cols) as f32 - (cols as f32 - 1.0) * 0.5;
        let row = (i / cols) as f32 - (rows as f32 - 1.0) * 0.5;
        // Pair geometries and textures so every (geometry, texture) combination forms a distinct
        // material/geometry bucket on the portable path while collapsing into 1 MDI dispatch on
        // the bindless fast path.
        let geo_idx = i % geometries.len();
        let tex_idx = (i / geometries.len() + i * 7) % texture_count;
        let mat = StandardMaterial::from_hex(0xffffff)
            .with_albedo_map(textures[tex_idx])
            .with_roughness(0.22 + (i % 7) as f32 * 0.09)
            .with_metallic(if i % 5 == 0 { 0.55 } else { 0.08 });
        let z = ((i % 4) as f32 - 1.5) * 0.55;
        let node = scene.add_mesh(
            Mesh::new(geometries[geo_idx].clone(), mat)
                .with_transform(Transform::from_xyz(col * pitch_x, -row * pitch_y, z))
                .with_cast_shadow(false),
        );
        nodes.push(node);
    }

    (scene, nodes)
}

fn animate_nodes(scene: &mut Scene, nodes: &[NodeId], frame_idx: usize) {
    let base_angle = frame_idx as f32 * 0.035;
    for (i, &node) in nodes.iter().enumerate() {
        if let Some(transform) = scene.transform_mut(node) {
            transform.rotation =
                Quat::from_rotation_y(base_angle + i as f32 * 0.11) * Quat::from_rotation_x(0.32);
        }
    }
}

fn run_bench_case(
    gpu: &GpuContext,
    bindless_opaque: bool,
    mesh_count: usize,
    texture_count: usize,
) -> Result<BenchResult, Box<dyn Error>> {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats);
    let mut renderer = Renderer::new(&gpu.device, formats).with_bindless_opaque(bindless_opaque);
    let (mut scene, nodes) = build_multi_texture_scene(mesh_count, texture_count);

    let cols = (mesh_count as f32).sqrt().ceil().max(1.0);
    let dist = (cols * 1.15).max(16.0);
    let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 200.0)
        .look_at(Vec3::new(0.0, 0.0, dist), Vec3::ZERO)
        .into_camera();

    for f in 0..WARMUP_FRAMES {
        animate_nodes(&mut scene, &nodes, f);
        renderer.render(&gpu.device, &gpu.queue, &scene, &camera, &target);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    }

    let mut submit_samples = Vec::with_capacity(SAMPLE_FRAMES);
    let mut frame_samples = Vec::with_capacity(SAMPLE_FRAMES);
    for f in 0..SAMPLE_FRAMES {
        animate_nodes(&mut scene, &nodes, WARMUP_FRAMES + f);
        let t0 = Instant::now();
        let cmd = renderer.encode(&gpu.device, &gpu.queue, &scene, &camera, &target);
        gpu.queue.submit([cmd]);
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        submit_samples.push(cpu_ms);
        frame_samples.push(total_ms);
    }

    Ok(BenchResult {
        cpu_submit_ms: TimingStats::from_samples(&submit_samples),
        total_frame_ms: TimingStats::from_samples(&frame_samples),
        stats: renderer.stats(),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let gpu_portable = match GpuContext::headless() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping bench_bindless_mdi (no GPU adapter): {e}");
            return Ok(());
        }
    };
    let gpu_bindless = GpuContext::headless_with(
        GpuContextOptions::new()
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    )?;

    let info = gpu_bindless.adapter.get_info();
    println!(
        "=== Relic Wave 35C Bindless Texture Array + Multi-Draw Indirect Benchmark ({WIDTH}x{HEIGHT} 4x MSAA) ==="
    );
    println!(
        "Adapter: {} ({:?}) | supports_bindless_textures={}",
        info.name,
        info.backend,
        supports_bindless_textures(&gpu_bindless.device),
    );
    if !supports_bindless_textures(&gpu_bindless.device) {
        println!("Adapter does not expose BINDLESS_TEXTURE_FEATURES; skipping comparison.");
        return Ok(());
    }

    for (meshes, textures) in [(256_usize, 32_usize), (512_usize, 64_usize)] {
        let portable = run_bench_case(&gpu_portable, false, meshes, textures)?;
        let bindless = run_bench_case(&gpu_bindless, true, meshes, textures)?;
        let submit_speedup =
            portable.cpu_submit_ms.median / bindless.cpu_submit_ms.median.max(1e-6);
        let frame_speedup =
            portable.total_frame_ms.median / bindless.total_frame_ms.median.max(1e-6);

        println!(
            "\n--- {meshes} Dynamic Opaque Meshes x {textures} Distinct PBR Textures (8 Geometries) ---"
        );
        println!(
            "  Portable (Features::empty()):  CPU submit median {:.3} ms (p90 {:.3} ms) | Total frame median {:.3} ms (p90 {:.3} ms) | draws={} bg_switches={} mdi={}",
            portable.cpu_submit_ms.median,
            portable.cpu_submit_ms.p90,
            portable.total_frame_ms.median,
            portable.total_frame_ms.p90,
            portable.stats.draw_calls,
            portable.stats.bind_group_switches,
            portable.stats.bindless_mdi_calls,
        );
        println!(
            "  Bindless + MDI (fast path):    CPU submit median {:.3} ms (p90 {:.3} ms) | Total frame median {:.3} ms (p90 {:.3} ms) | draws={} bg_switches={} mdi={} (collapsed={})",
            bindless.cpu_submit_ms.median,
            bindless.cpu_submit_ms.p90,
            bindless.total_frame_ms.median,
            bindless.total_frame_ms.p90,
            bindless.stats.draw_calls,
            bindless.stats.bind_group_switches,
            bindless.stats.bindless_mdi_calls,
            bindless.stats.bindless_collapsed_draws,
        );
        println!(
            "  Delta: CPU submit {:.2}x faster | Total frame {:.2}x faster | Draw calls {} -> {} | Bind-group switches {} -> {}",
            submit_speedup,
            frame_speedup,
            portable.stats.draw_calls,
            bindless.stats.draw_calls,
            portable.stats.bind_group_switches,
            bindless.stats.bind_group_switches,
        );
        let _ = (portable.cpu_submit_ms.mean, portable.cpu_submit_ms.min);
    }

    Ok(())
}
