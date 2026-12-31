//! Paired `--release` GPU benchmark for Wave 40A comparing:
//! 1. **CPU-Submitted Per-Mesh / Per-Material / Per-LOD Draws** (`with_bindless_opaque(false)`), vs
//! 2. **GPU-Driven Frustum + Hi-Z Occlusion Culling -> Bindless MDI** (`with_bindless_opaque(true)`)
//!
//! across **25,000** heterogeneous 3-LOD multi-material props (`48` `InstancedMesh` batches × `3`
//! LOD tiers = `144` `(geometry, LOD, texture)` combinations across `16` distinct procedural PBR
//! textures) behind towering fortified stone occluder walls at `1600 × 900` (`4×` MSAA).
//!
//! Run:
//!   `cargo run -p relic-render --example bench_gpu_driven_mdi --features compute --release`

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::PI;
use std::time::Instant;

use glam::{Mat4, Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BoxGeometry, CapsuleGeometry, ConeGeometry, CylinderGeometry, DirectionalLight,
    Geometry, HemisphereLight, InstancedMesh, Mesh, PerspectiveCamera, Scene, SphereGeometry,
    StandardMaterial, Texture2D, TorusGeometry,
};
use relic_render::{
    GpuContext, GpuContextOptions, GpuDrivenBindlessStats, OffscreenTarget, RenderStats, Renderer,
    TargetFormats, supports_bindless_textures, wgpu,
};

const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;
const PROP_COUNT: usize = 25_000;
const TEXTURE_COUNT: usize = 16;
const ARCHETYPE_COUNT: usize = 6;
const VARIANTS_PER_ARCHETYPE: usize = 8;
const BATCH_COUNT: usize = ARCHETYPE_COUNT * VARIANTS_PER_ARCHETYPE;
const WARMUP_FRAMES: usize = 16;
const SAMPLE_FRAMES: usize = 64;

#[derive(Clone, Copy, Debug)]
struct TimingStats {
    median: f64,
    p90: f64,
    mean: f64,
}

impl TimingStats {
    fn from_samples(raw: &[f64]) -> Self {
        if raw.is_empty() {
            return Self {
                median: 0.0,
                p90: 0.0,
                mean: 0.0,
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
        let p90 = sorted[((n - 1) * 90) / 100];
        let mean = sorted.iter().sum::<f64>() / (n as f64);
        Self { median, p90, mean }
    }
}

struct BenchRun {
    cpu_submit_ms: TimingStats,
    gpu_frame_ms: TimingStats,
    render_stats: RenderStats,
    cull_stats: GpuDrivenBindlessStats,
}

fn build_25k_fortified_city_scene() -> Scene {
    let mut scene = Scene::new()
        .with_background(0x16202e)
        .with_ambient_light(AmbientLight::new(0xd9e4f5, 0.20))
        .with_hemisphere_light(HemisphereLight::new(0x9fc4f8, 0x4f3e2f, 0.38))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(0.55, 0.60, 0.58).normalize(), 2.6)
                .with_color_hex(0xffdaa8)
                .with_cast_shadow(false),
        );

    // Towering normal-mapped solid masonry occluder walls & paved terrace floor.
    let wall_albedo = scene.add_texture(Texture2D::checkerboard(64, 8, 0xd8c8b0, 0xa8967c));
    let wall_normal = scene.add_texture(Texture2D::normal_wave(64, 6.0, 0.75));
    let wall_mat = StandardMaterial::from_hex(0xe2d4bf)
        .with_roughness(0.72)
        .with_albedo_map(wall_albedo)
        .with_normal_map(wall_normal);

    scene.add_mesh(
        Mesh::new(BoxGeometry::new(140.0, 0.6, 180.0), wall_mat)
            .with_xyz(0.0, -0.3, -48.0)
            .with_cast_shadow(false),
    );
    for sign in [-1.0_f32, 1.0_f32] {
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(45.0, 14.8, 3.4), wall_mat)
                .with_xyz(sign * 26.7, 7.4, -2.1)
                .with_cast_shadow(false),
        );
        scene.add_mesh(
            Mesh::new(BoxGeometry::new(3.6, 17.8, 4.4), wall_mat)
                .with_xyz(sign * 6.0, 8.9, -1.8)
                .with_cast_shadow(false),
        );
    }
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(8.6, 5.4, 3.5), wall_mat)
            .with_xyz(0.0, 11.9, -2.1)
            .with_cast_shadow(false),
    );
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(30.0, 14.4, 3.2), wall_mat)
            .with_xyz(0.0, 7.2, -34.0)
            .with_cast_shadow(false),
    );

    let mut prop_tex_ids = Vec::with_capacity(TEXTURE_COUNT);
    for t in 0..TEXTURE_COUNT {
        let r = (70.0 + 175.0 * hash(t as i32, 3)) as u32;
        let g = (65.0 + 175.0 * hash(t as i32, 7)) as u32;
        let b = (60.0 + 180.0 * hash(t as i32, 13)) as u32;
        let c1 = (r << 16) | (g << 8) | b;
        let c2 = ((c1 >> 1) & 0x7f7f7f) ^ 0x241e18;
        prop_tex_ids.push(scene.add_texture(Texture2D::checkerboard(
            64,
            2 + (t as u32 % 4) * 2,
            c1,
            c2,
        )));
    }

    let lod0: [Geometry; ARCHETYPE_COUNT] = [
        CylinderGeometry::uniform(0.36, 2.85, 22),
        ConeGeometry::new(0.46, 3.85, 16),
        SphereGeometry::new(0.54, 22),
        TorusGeometry::new(0.44, 0.16, 16, 32),
        BoxGeometry::new(0.88, 2.75, 0.52),
        CapsuleGeometry::new(0.34, 1.45, 8, 18),
    ];
    let lod1: [Geometry; ARCHETYPE_COUNT] = [
        CylinderGeometry::uniform(0.36, 2.85, 10),
        ConeGeometry::new(0.46, 3.85, 8),
        SphereGeometry::new(0.54, 12),
        TorusGeometry::new(0.44, 0.16, 8, 16),
        BoxGeometry::new(0.88, 2.75, 0.52),
        CapsuleGeometry::new(0.34, 1.45, 4, 10),
    ];
    let lod2: [Geometry; ARCHETYPE_COUNT] = [
        CylinderGeometry::uniform(0.36, 2.85, 6),
        ConeGeometry::new(0.46, 3.85, 5),
        SphereGeometry::new(0.54, 6),
        TorusGeometry::new(0.44, 0.16, 5, 10),
        BoxGeometry::new(0.88, 2.75, 0.52),
        CapsuleGeometry::new(0.34, 1.45, 3, 6),
    ];

    let mut buckets: Vec<Vec<Mat4>> = (0..BATCH_COUNT).map(|_| Vec::with_capacity(540)).collect();
    for i in 0..PROP_COUNT {
        let slot = i % 50;
        let group = i / 50;
        let seed = i as i32;
        let h1 = hash(seed, 17);
        let h2 = hash(seed, 53);
        let h3 = hash(seed, 97);

        let (pos, yaw, scale, arch) = if slot < 6 {
            let fore_idx = group * 6 + slot;
            let lane = fore_idx % 8;
            let row = fore_idx / 8;
            let base_x = (-14.0 + (lane as f32) * 4.0) + (h2 - 0.5) * 0.5;
            let z = 2.6 + ((row % 22) as f32) * 0.92;
            (
                Vec3::new(base_x, 1.3, z),
                (h1 - 0.5) * 0.5,
                0.85 + h3 * 0.25,
                fore_idx % ARCHETYPE_COUNT,
            )
        } else if slot < 9 {
            let ave_idx = group * 3 + (slot - 6);
            let side = if ave_idx.is_multiple_of(2) { -1.0 } else { 1.0 };
            let row = ave_idx / 4;
            (
                Vec3::new(
                    side * (1.8 + (ave_idx % 2) as f32 * 0.9),
                    1.3,
                    -5.4 - (row % 28) as f32 * 0.95,
                ),
                side * PI * 0.5,
                0.88 + h3 * 0.20,
                ave_idx % ARCHETYPE_COUNT,
            )
        } else {
            let city_idx = group * 41 + (slot - 9);
            let z_frac = (((city_idx * 73) % 997) as f32 + h1) / 998.0;
            let z = -6.4 - z_frac * 108.0;
            let dist = (25.5 - z).max(28.0);
            let half_w = (dist * 0.49).min(43.5);
            let x = if city_idx.is_multiple_of(7) {
                let side = if (city_idx / 7).is_multiple_of(2) {
                    -1.0
                } else {
                    1.0
                };
                side * (half_w + 6.0 + h2 * 14.0)
            } else if z < -37.2 && city_idx.is_multiple_of(5) {
                (h2 - 0.5) * 24.0
            } else {
                let side = if city_idx.is_multiple_of(2) {
                    -1.0
                } else {
                    1.0
                };
                side * (5.4 + h2 * (half_w - 5.4).max(2.0))
            };
            (
                Vec3::new(x, 1.3, z),
                h1 * PI,
                0.78 + h3 * 0.32,
                city_idx % ARCHETYPE_COUNT,
            )
        };
        let var = (i * 7 + arch * 3) % VARIANTS_PER_ARCHETYPE;
        let xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(yaw),
            pos,
        );
        buckets[arch * VARIANTS_PER_ARCHETYPE + var].push(xf);
    }

    for arch in 0..ARCHETYPE_COUNT {
        for var in 0..VARIANTS_PER_ARCHETYPE {
            let idx = arch * VARIANTS_PER_ARCHETYPE + var;
            let tex_slot = (arch * 3 + var * 2) % TEXTURE_COUNT;
            let mat = StandardMaterial::from_hex(0xffffff)
                .with_albedo_map(prop_tex_ids[tex_slot])
                .with_metallic(if var.is_multiple_of(4) { 0.35 } else { 0.06 })
                .with_roughness(0.28 + (var % 5) as f32 * 0.10);
            scene.add_instanced_mesh(
                InstancedMesh::from_matrices(
                    lod0[arch].clone(),
                    mat,
                    std::mem::take(&mut buckets[idx]),
                )
                .with_lod_level(26.0, lod1[arch].clone())
                .with_lod_level(58.0, lod2[arch].clone())
                .with_cast_shadow(false),
            );
        }
    }

    scene
}

fn camera_for_frame(aspect: f32, frame_idx: usize) -> relic_core::Camera {
    // Gentle camera sway across the entrance plaza so every frame exercises live frustum + Hi-Z
    // + LOD evaluation (preventing trivial static-frame no-op shortcuts on either path).
    let phase = (frame_idx as f32) * 0.07;
    let eye = Vec3::new(1.6 * phase.sin(), 4.8 + 0.35 * (phase * 0.7).cos(), 25.5);
    let target = Vec3::new(0.6 * (phase * 0.5).cos(), 3.9, -12.0);
    PerspectiveCamera::new(0.66, aspect, 0.4, 300.0)
        .look_at(eye, target)
        .into_camera()
}

fn run_case(
    gpu: &GpuContext,
    scene: &Scene,
    bindless_gpu_driven: bool,
) -> Result<BenchRun, Box<dyn Error>> {
    let formats = TargetFormats::default();
    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT, formats);
    let mut renderer =
        Renderer::new(&gpu.device, formats).with_bindless_opaque(bindless_gpu_driven);
    let aspect = target.aspect();

    for f in 0..WARMUP_FRAMES {
        let cam = camera_for_frame(aspect, f);
        renderer.render(&gpu.device, &gpu.queue, scene, &cam, &target);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    }

    let mut cpu_samples = Vec::with_capacity(SAMPLE_FRAMES);
    let mut gpu_samples = Vec::with_capacity(SAMPLE_FRAMES);
    for f in 0..SAMPLE_FRAMES {
        let cam = camera_for_frame(aspect, WARMUP_FRAMES + f);
        let t0 = Instant::now();
        let cmd = renderer.encode(&gpu.device, &gpu.queue, scene, &cam, &target);
        gpu.queue.submit([cmd]);
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        cpu_samples.push(cpu_ms);
        gpu_samples.push(total_ms);
    }

    let cull_stats = if bindless_gpu_driven {
        renderer.read_bindless_cull_stats(&gpu.device, &gpu.queue)?
    } else {
        GpuDrivenBindlessStats::default()
    };

    Ok(BenchRun {
        cpu_submit_ms: TimingStats::from_samples(&cpu_samples),
        gpu_frame_ms: TimingStats::from_samples(&gpu_samples),
        render_stats: renderer.stats(),
        cull_stats,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let gpu = match GpuContext::headless_with(
        GpuContextOptions::new()
            .with_compute(true)
            .with_bindless_textures(true)
            .with_multi_draw_indirect_count(true),
    ) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping bench_gpu_driven_mdi (no GPU adapter): {e}");
            return Ok(());
        }
    };
    let info = gpu.adapter.get_info();
    println!(
        "=== Relic Wave 40A Paired Benchmark: 25,000 Heterogeneous Multi-Material 3-LOD Props Behind Occluder Walls ({WIDTH}x{HEIGHT} 4x MSAA) ==="
    );
    println!(
        "Adapter: {} ({:?}) | supports_bindless_textures={}",
        info.name,
        info.backend,
        supports_bindless_textures(&gpu.device),
    );
    if !supports_bindless_textures(&gpu.device) {
        println!("Adapter lacks BINDLESS_TEXTURE_FEATURES; skipping paired comparison.");
        return Ok(());
    }

    let scene = build_25k_fortified_city_scene();
    let cpu_per_mesh = run_case(&gpu, &scene, false)?;
    let gpu_driven_mdi = run_case(&gpu, &scene, true)?;

    let cpu_speedup =
        cpu_per_mesh.cpu_submit_ms.median / gpu_driven_mdi.cpu_submit_ms.median.max(1e-6);
    let frame_speedup =
        cpu_per_mesh.gpu_frame_ms.median / gpu_driven_mdi.gpu_frame_ms.median.max(1e-6);

    println!(
        "  CPU-Submitted Per-Mesh/LOD Draws:  frame median {:.3} ms (p90 {:.3} ms, mean {:.3} ms) | CPU submit median {:.3} ms (p90 {:.3} ms) | draws={} bg_switches={}",
        cpu_per_mesh.gpu_frame_ms.median,
        cpu_per_mesh.gpu_frame_ms.p90,
        cpu_per_mesh.gpu_frame_ms.mean,
        cpu_per_mesh.cpu_submit_ms.median,
        cpu_per_mesh.cpu_submit_ms.p90,
        cpu_per_mesh.render_stats.draw_calls,
        cpu_per_mesh.render_stats.bind_group_switches,
    );
    println!(
        "  GPU-Driven Hi-Z + Bindless MDI:    frame median {:.3} ms (p90 {:.3} ms, mean {:.3} ms) | CPU submit median {:.3} ms (p90 {:.3} ms) | draws={} bg_switches={} mdi_calls={}",
        gpu_driven_mdi.gpu_frame_ms.median,
        gpu_driven_mdi.gpu_frame_ms.p90,
        gpu_driven_mdi.gpu_frame_ms.mean,
        gpu_driven_mdi.cpu_submit_ms.median,
        gpu_driven_mdi.cpu_submit_ms.p90,
        gpu_driven_mdi.render_stats.draw_calls,
        gpu_driven_mdi.render_stats.bind_group_switches,
        gpu_driven_mdi.render_stats.bindless_mdi_calls,
    );
    println!(
        "  GPU Culler Telemetry:              total={} | visible={} | frustum_culled={} | hiz_occluded={} ({:.1}%) | mdi_draw_calls={}",
        gpu_driven_mdi.cull_stats.total_instances,
        gpu_driven_mdi.cull_stats.visible_instances,
        gpu_driven_mdi.cull_stats.frustum_culled,
        gpu_driven_mdi.cull_stats.hiz_culled,
        gpu_driven_mdi.cull_stats.hiz_occluded_ratio() * 100.0,
        gpu_driven_mdi.cull_stats.mdi_draw_calls,
    );
    println!(
        "  Speedup:                           Total frame {:.2}x faster | CPU submit {:.2}x faster | Draw calls {} -> {}",
        frame_speedup,
        cpu_speedup,
        cpu_per_mesh.render_stats.draw_calls,
        gpu_driven_mdi.render_stats.draw_calls,
    );

    Ok(())
}
