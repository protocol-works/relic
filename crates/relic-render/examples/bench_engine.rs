//! Self-contained repeatable `--release` CPU + GPU engine benchmark suite (`bench_engine`).
//!
//! Measures median, mean, and p90 `ms/frame`, `us/step`, and `ns/ray` across synthetic,
//! general-purpose Relic engine workloads (zero demo-scene dependencies) at Retina resolution
//! (`2560×1440`, `4×` MSAA, HDR [`EffectComposer`] ON), synchronizing every GPU frame with
//! `device.poll(wgpu::PollType::wait_indefinitely())`:
//!
//! 1. **EffectComposer HDR PostFX (`2560×1440` 4× MSAA -> LDR)**: isolated SSAO + cross-bilateral
//!    blur + 5-mip Jimenez Bloom + ACES tone mapping + FXAA 3.11 + silhouette outline overlay.
//! 2. **128-Light PBR Grid + CSM/Point Shadows + PostFX (`2560×1440` 4× MSAA)**: `196` instanced
//!    PBR & physical materials under `128` dynamic lights (`3`-cascade CSM directional + `6`-face
//!    omnidirectional point shadow + `126` local-range point/spot lights) + HDR PostFX.
//!    Its 3-light variant is repeated with a ground mirror, a render target and a per-frame
//!    reflection probe, to price each kind of offscreen view.
//! 3. **250,000 `PointsPass` Particle Cloud + PostFX (`2560×1440` 4× MSAA)**: `250,000` instanced
//!    anti-aliased 3D soft-disc particles rendered into `4×` MSAA HDR + PostFX.
//! 4. **WebGPU Compute (`1,048,576` `GpuParticleSystem` + `48×32` PBD `GpuSpringCloth`)**: both
//!    isolated 6-substep `GpuSpringCloth::step` dispatch cost and full compute + HDR PostFX frame.
//! 5. **CPU `PhysicsWorld` (`200` bodies: box stacks, spheres, capsules, joints, concave `TriMesh`,
//!    `300` steps = `1,200` substeps)**: pure CPU broadphase + narrow-phase + PGS solver `us/step`.
//! 6. **CPU SAH `Bvh` Raycasting (`10,000` rays vs `10,240`-triangle mesh `Bvh`)**: pure CPU
//!    `ns/ray`.
//! 7. **`1,000,000` `SplatPass` Gaussian splats**: the frame with a still camera, and a re-sort
//!    on the CPU and on the GPU.
//! 8. **`50,000`-prop scatter**: `Scene::pick_screen` and the full PBR + shadow frame for one
//!    `InstancedMesh` node against one `Mesh` node per prop: still, with every prop moving each
//!    frame, and with their parent moving each frame.
//! 9. **`50,000`-prop mixed scatter**: the same for one `BatchedMesh` node of four geometries
//!    against one `Mesh` node per prop.
//! 10. **Skinned and VAT meshes**: a frame filled by skinned spheres, and one filled by bicubic
//!     VAT sheets, each under one shadowed sun. `--skinned-vat-only` runs just these.

#![forbid(unsafe_code)]

use std::error::Error;
use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "compute")]
use glam::Vec2;
use glam::{Quat, Vec3};
use relic_core::math::hash;
use relic_core::{
    AmbientLight, BatchedMesh, BoxGeometry, Camera, CapsuleGeometry, ConeGeometry, CubeCamera,
    CylinderGeometry, DirectionalLight, EnvironmentConfig, EnvironmentMap, GaussianSplat,
    GaussianSplatCloud, InstancedMesh, Mesh, MeshData, NodeId, PerspectiveCamera, PhysicalMaterial,
    PlaneGeometry, PointLight, Ray, Reflector, RefreshPolicy, RenderTarget, Scene, Skeleton,
    SkinnedMesh, SphereGeometry, SpotLight, StandardMaterial, TorusGeometry, Transform, VatMesh,
    VatSource, Vertex, pack_vat_position_texture, sphere_mesh,
};
use relic_physics::{
    ContactRefresh, DistanceJoint, HingeJoint, PhysicsShape, PhysicsWorld, RigidBody,
};
use relic_render::{
    BloomConfig, EffectComposer, GpuContext, LightShaftConfig, OffscreenTarget, OutlineConfig,
    PointInstance, PointsPass, PostProcessConfig, Renderer, SplatPass, SplatSort, SplatSortMode,
    SsaoConfig, TaaConfig, TargetFormats,
};
#[cfg(feature = "compute")]
use relic_render::{
    ClothParams, ClothPins, GpuParticleParams, GpuParticleSystem, GpuSpringCloth, Lighting,
};

const RETINA_WIDTH: u32 = 2560;
const RETINA_HEIGHT: u32 = 1440;
const GPU_WARMUP_FRAMES: usize = 12;
const GPU_SAMPLE_FRAMES: usize = 40;
const PHYSICS_STEPS_PER_TRIAL: usize = 300;
const PHYSICS_TRIALS: usize = 7;
const BVH_RAY_COUNT: usize = 10_000;
const BVH_WARMUP_PASSES: usize = 3;
const BVH_SAMPLE_PASSES: usize = 25;

#[derive(Clone, Copy, Debug)]
struct Stats {
    median: f64,
    mean: f64,
    p90: f64,
    min: f64,
}

impl Stats {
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
        let sum: f64 = sorted.iter().sum();
        let mean = sum / (n as f64);
        let p90_idx = ((n - 1) * 90) / 100;
        Self {
            median,
            mean,
            p90: sorted[p90_idx],
            min: sorted[0],
        }
    }
}

/// `ranged_lights` local-range point lights (`125` for the full 128-light scene) on top of the
/// directional, shadow-casting point and spot lights.
fn build_synthetic_128_light_pbr_scene(ranged_lights: u32) -> (Scene, Camera, NodeId) {
    let env = Arc::new(EnvironmentMap::sunset_sky(
        96,
        48,
        Vec3::new(-0.45, 0.38, -0.80).normalize(),
    ));
    let mut scene = Scene::new()
        .with_background(0x06080f)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.06))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.55, 0.78, 0.30), 2.1)
                .with_color_hex(0xfff1dc)
                .with_csm(3, 44.0),
        )
        .with_environment(
            EnvironmentConfig::from_arc(env)
                .with_intensity(1.0)
                .with_skybox(true),
        );

    // Floor + architectural stepped blocks for realistic multi-depth SSAO and shadow receiving.
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(42.0, 42.0),
            StandardMaterial::dielectric_hex(0x1b2130, 0.78),
        )
        .with_xyz(0.0, 0.0, 0.0)
        .with_cast_shadow(false),
    );

    // 14 x 14 = 196 synthetic PBR & physical-material objects across [-13..+13]^2.
    let mut selected_node = None;
    for gz in 0..14_i32 {
        for gx in 0..14_i32 {
            let idx = (gz * 14 + gx) as u32;
            let x = (gx as f32 - 6.5) * 1.85;
            let z = (gz as f32 - 6.5) * 1.85;
            let mat = match idx % 16 {
                0 => PhysicalMaterial::clearcoat_paint(0xd93829, 0.28, 0.06),
                5 => PhysicalMaterial::velvet(0x4f359b, 0xb89cff, 0.42),
                11 => PhysicalMaterial::refractive_glass(0xd8f3ff, 1.52, 0.04),
                _ if idx.is_multiple_of(3) => {
                    StandardMaterial::metal_hex(0xd8a24a, 0.14 + 0.04 * ((idx % 5) as f32))
                }
                _ => StandardMaterial::dielectric_hex(0x8ea0b8, 0.32 + 0.06 * ((idx % 6) as f32)),
            };
            let geom = match idx % 4 {
                0 => SphereGeometry::new(0.52, 24),
                1 => BoxGeometry::new(0.84, 1.15, 0.84),
                2 => CylinderGeometry::uniform(0.44, 1.24, 24),
                _ => TorusGeometry::new(0.46, 0.16, 18, 36),
            };
            let node = scene.add_mesh(Mesh::new(geom, mat).with_xyz(x, 0.62, z));
            if gx == 7 && gz == 7 {
                selected_node = Some(node);
            }
        }
    }
    let outlined = selected_node.unwrap_or_else(|| {
        scene.add_mesh(Mesh::new(
            SphereGeometry::new(0.6, 20),
            StandardMaterial::gold(),
        ))
    });
    scene.set_outlined_nodes([outlined]);

    // 1 shadow-casting omnidirectional point light (6 tiles) + 1 spot light + 125 local-range
    // point lights => 128 total active lights (1 directional + 1 spot + 126 point).
    scene.add_point_light(
        PointLight::new(Vec3::new(0.5, 3.2, 1.2), 0xffb347, 5.5, 14.0).with_cast_shadow(true),
    );
    scene.add_spot_light(SpotLight::look_at(
        Vec3::new(6.0, 7.5, 6.0),
        Vec3::ZERO,
        0x56e4ff,
        18.0,
        22.0,
        0.48,
    ));
    for k in 0..ranged_lights {
        let ring = (k % 5) as f32;
        let angle = (k as f32 / 125.0) * TAU * 5.0 + ring * 0.7;
        let radius = 2.6 + ring * 2.55;
        let pos = Vec3::new(
            angle.cos() * radius,
            1.15 + 0.35 * (ring * 1.3).sin(),
            angle.sin() * radius,
        );
        let color = match k % 4 {
            0 => 0x38bdf8,
            1 => 0xffb347,
            2 => 0x5ef2a8,
            _ => 0xf472b6,
        };
        // Local cutoff range 4.8..6.2 so each fragment only lies inside a realistic subset of lights!
        let range = 4.8 + ((k % 3) as f32) * 0.7;
        scene.add_point_light(PointLight::new(pos, color, 1.15, range));
    }

    let aspect = RETINA_WIDTH as f32 / RETINA_HEIGHT as f32;
    let camera = PerspectiveCamera::new(0.82, aspect, 0.2, 120.0)
        .look_at(Vec3::new(0.0, 8.8, 15.5), Vec3::new(0.0, 0.5, 0.0))
        .into_camera();
    (scene, camera, outlined)
}

fn pbr_bench_postfx() -> PostProcessConfig {
    PostProcessConfig::new()
        .with_exposure(1.04)
        .with_bloom(
            BloomConfig::default()
                .with_threshold(0.88)
                .with_intensity(0.35),
        )
        .with_ssao(SsaoConfig::default().with_radius(0.55).with_intensity(1.15))
        .with_outline(OutlineConfig::gold(2.5))
        .with_fxaa(true)
}

/// The full PBR + PostFX frame of benchmark 2 with `ranged_lights` local point lights and
/// clustered light culling on or off. With no local lights the scene keeps its shadowed point
/// and spot lights, which have a range, so that frame still takes the culled path.
fn bench_pbr_frame(
    gpu: &GpuContext,
    target: &OffscreenTarget,
    ranged_lights: u32,
    light_culling: bool,
) -> Result<Stats, Box<dyn Error>> {
    let (scene, camera, _outlined) = build_synthetic_128_light_pbr_scene(ranged_lights);
    bench_scene_frame(gpu, target, &scene, &camera, light_culling)
}

/// Offscreen views a benchmark frame can carry on top of the 3-light PBR frame.
#[derive(Clone, Copy)]
enum OffscreenLoad {
    /// A ground mirror: one extra view of the scene at the main view's size.
    Mirror,
    /// A `1024×1024` render target shown on a screen, redrawn every frame.
    Target,
    /// A `256` px cube-camera probe lighting one sphere, re-captured every frame.
    Probe,
}

/// The 3-light PBR + PostFX frame with one kind of offscreen view added.
fn bench_offscreen_frame(
    gpu: &GpuContext,
    target: &OffscreenTarget,
    load: OffscreenLoad,
) -> Result<Stats, Box<dyn Error>> {
    let (mut scene, camera, _outlined) = build_synthetic_128_light_pbr_scene(0);
    match load {
        OffscreenLoad::Mirror => {
            scene.add_reflector(Reflector::new(40.0, 40.0).with_position(Vec3::Y * 0.05));
        }
        OffscreenLoad::Target => {
            let view = scene.add_render_target(RenderTarget::new(1024, 1024, camera));
            scene.add_mesh(
                Mesh::new(
                    BoxGeometry::new(3.0, 3.0, 0.1),
                    StandardMaterial::from_hex(0xffffff).with_emissive_map(view.texture()),
                )
                .with_position(Vec3::Y * 6.0),
            );
        }
        OffscreenLoad::Probe => {
            let at = Vec3::Y * 6.0;
            let probe = scene.add_cube_camera(
                CubeCamera::new(at)
                    .with_resolution(256)
                    .with_refresh(RefreshPolicy::EveryFrame),
            );
            scene.add_mesh(
                Mesh::new(
                    SphereGeometry::new(1.0, 48),
                    StandardMaterial::metal_hex(0xffffff, 0.05),
                )
                .with_position(at)
                .with_env_probe(probe),
            );
        }
    }
    bench_scene_frame(gpu, target, &scene, &camera, true)
}

/// Median frame time of `scene` through the renderer and the benchmark's PostFX chain.
fn bench_scene_frame(
    gpu: &GpuContext,
    target: &OffscreenTarget,
    scene: &Scene,
    camera: &Camera,
    light_culling: bool,
) -> Result<Stats, Box<dyn Error>> {
    let (mut scene, fx) = (scene, pbr_bench_postfx());
    bench_animated_frame(
        gpu,
        target,
        &mut scene,
        camera,
        light_culling,
        fx,
        |_, _| {},
    )
}

/// [`bench_scene_frame`] for a scene that `animate(scene, frame)` changes before each frame.
/// The change itself is not timed, only the frame that has to pick it up.
fn bench_animated_frame<S: std::ops::Deref<Target = Scene>>(
    gpu: &GpuContext,
    target: &OffscreenTarget,
    scene: &mut S,
    camera: &Camera,
    light_culling: bool,
    postfx: PostProcessConfig,
    mut animate: impl FnMut(&mut S, usize),
) -> Result<Stats, Box<dyn Error>> {
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    renderer.set_light_culling(light_culling);
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        postfx,
    );
    let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for frame in 0..GPU_WARMUP_FRAMES + GPU_SAMPLE_FRAMES {
        animate(scene, frame);
        let t0 = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-pbr-variant"),
            });
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            scene,
            camera,
            target,
        );
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= GPU_WARMUP_FRAMES {
            samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
    }
    Ok(Stats::from_samples(&samples_ms))
}

fn bench_postfx_and_128_light_pbr(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<(Stats, Stats), Box<dyn Error>> {
    let (scene, camera, _outlined) = build_synthetic_128_light_pbr_scene(125);
    let mut renderer = Renderer::new(&gpu.device, target.formats());
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        pbr_bench_postfx(),
    );

    // Warm up full scene + PostFX (populates HDR depth, HDR color, and outline mask).
    for _ in 0..GPU_WARMUP_FRAMES {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-pbr-warmup"),
            });
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            target,
        );
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    }

    // 1. Isolated EffectComposer::encode_post over the populated 2560x1440 4x MSAA HDR + depth buffer.
    let mut post_only_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for _ in 0..GPU_SAMPLE_FRAMES {
        let t0 = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-postfx-only"),
            });
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &camera, target);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        post_only_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    // 2. Full 128-Light PBR Grid + 9 Shadow Tiles + IBL + Refraction + HDR PostFX frame.
    let mut full_pbr_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for _ in 0..GPU_SAMPLE_FRAMES {
        let t0 = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-pbr-128-lights"),
            });
        renderer.encode_with_composer(
            &mut composer,
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &scene,
            &camera,
            target,
        );
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        full_pbr_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    Ok((
        Stats::from_samples(&post_only_ms),
        Stats::from_samples(&full_pbr_ms),
    ))
}

fn bench_250k_points_pass(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<Stats, Box<dyn Error>> {
    const PARTICLE_COUNT: usize = 250_000;
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        PostProcessConfig::new(),
    );
    let mut points = PointsPass::new(&gpu.device, composer.hdr_formats(), PARTICLE_COUNT);

    let mut instances = Vec::with_capacity(PARTICLE_COUNT);
    for i in 0..PARTICLE_COUNT {
        let fi = i as f32;
        let arm = (i % 4) as f32;
        let u = (fi + 0.5) / (PARTICLE_COUNT as f32);
        let r = 1.4 + 9.5 * u.sqrt();
        let angle = (arm * 0.25) * TAU + r * 0.85 + (fi * 0.618_034).fract() * 0.55;
        let y = (((i * 73) % 101) as f32 / 100.0 - 0.5) * 2.4 * (1.15 - 0.6 * u);
        let pos = Vec3::new(angle.cos() * r, y, angle.sin() * r);
        let col = match i % 3 {
            0 => [0.22, 0.82, 1.00, 0.35],
            1 => [1.00, 0.68, 0.18, 0.35],
            _ => [0.92, 0.28, 0.82, 0.35],
        };
        instances.push(PointInstance::world(pos, 0.032, col));
    }

    let aspect = target.aspect();
    let camera = PerspectiveCamera::new(0.80, aspect, 0.2, 80.0)
        .look_at(Vec3::new(0.0, 5.2, 13.5), Vec3::ZERO);
    let vp = [target.width() as f32, target.height() as f32];
    points.upload(&gpu.queue, &camera, vp, None, &instances);

    for _ in 0..GPU_WARMUP_FRAMES {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-points-warmup"),
            });
        {
            let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            points.draw_range(&mut pass, 0..(PARTICLE_COUNT as u32), None, true, false);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &camera, target);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    }

    let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for _ in 0..GPU_SAMPLE_FRAMES {
        let t0 = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-points-250k"),
            });
        {
            let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            points.draw_range(&mut pass, 0..(PARTICLE_COUNT as u32), None, true, false);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &camera, target);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    Ok(Stats::from_samples(&samples_ms))
}

/// One million anisotropic splats: frame time with a still camera (no sort), and the cost of
/// one re-sort per sort path, each timed from `prepare` to the GPU finishing it.
struct SplatReport {
    still_frame: Stats,
    cpu_sort: Stats,
    gpu_sort: Option<Stats>,
}

fn bench_1m_splat_pass(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<SplatReport, Box<dyn Error>> {
    const SPLAT_COUNT: i32 = 1_000_000;
    let cloud = GaussianSplatCloud::from_splats(
        (0..SPLAT_COUNT)
            .map(|i| {
                let unit = |channel| hash(i, channel) * 2.0 - 1.0;
                let position = Vec3::new(unit(1), unit(2) * 0.5, unit(3)) * 6.0;
                let scale = Vec3::new(0.01 + 0.03 * hash(i, 4), 0.01, 0.01 + 0.02 * hash(i, 5));
                let rotation = Quat::from_euler(glam::EulerRot::XYZ, unit(6) * 3.0, unit(7), 0.0);
                GaussianSplat::new(position, scale, rotation)
                    .with_color([hash(i, 8), hash(i, 9), hash(i, 10)])
                    .with_opacity(0.6)
            })
            .collect(),
    );
    let pass = SplatPass::new(&gpu.device, target.formats());
    let viewport = [target.width() as f32, target.height() as f32];
    let camera_at = |angle: f32| -> Camera {
        PerspectiveCamera::new(0.80, target.aspect(), 0.2, 80.0)
            .look_at(
                Vec3::new(angle.sin() * 14.0, 5.0, angle.cos() * 14.0),
                Vec3::ZERO,
            )
            .into()
    };

    // A new view direction every sample, so every `prepare` sorts.
    let sort_samples = |mode: SplatSortMode| -> Result<Option<Stats>, Box<dyn Error>> {
        let mut mesh = pass
            .upload(&gpu.device, &gpu.queue, &cloud)?
            .with_sort_mode(mode);
        let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
        for frame in 0..GPU_WARMUP_FRAMES + GPU_SAMPLE_FRAMES {
            let camera = camera_at(frame as f32 * 0.01);
            let t0 = Instant::now();
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let sort = pass.prepare(&gpu.queue, &mut enc, &mut mesh, &camera, viewport);
            gpu.queue.submit([enc.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
            if mode == SplatSortMode::Auto && sort != SplatSort::Gpu {
                return Ok(None);
            }
            if frame >= GPU_WARMUP_FRAMES {
                samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
        }
        Ok(Some(Stats::from_samples(&samples_ms)))
    };
    let cpu_sort = sort_samples(SplatSortMode::Cpu)?.unwrap_or(Stats::from_samples(&[]));
    let gpu_sort = if pass.supports_gpu_sort() {
        sort_samples(SplatSortMode::Auto)?
    } else {
        None
    };

    let mut mesh = pass.upload(&gpu.device, &gpu.queue, &cloud)?;
    let camera = camera_at(0.0);
    let mut samples_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for frame in 0..GPU_WARMUP_FRAMES + GPU_SAMPLE_FRAMES {
        let t0 = Instant::now();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pass.prepare(&gpu.queue, &mut enc, &mut mesh, &camera, viewport);
        pass.draw(&mut target.begin(&mut enc, wgpu::Color::BLACK), &mesh);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= GPU_WARMUP_FRAMES {
            samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
    }

    Ok(SplatReport {
        still_frame: Stats::from_samples(&samples_ms),
        cpu_sort,
        gpu_sort,
    })
}

fn build_synthetic_concave_bowl(
    inner_r: f32,
    outer_r: f32,
    floor_y: f32,
    segments: u32,
) -> MeshData {
    let segs = segments.max(8);
    let mut vertices = Vec::with_capacity((segs as usize) * 3 + 1);
    let mut indices = Vec::with_capacity((segs as usize) * 9);
    vertices.push(Vertex::new(
        [0.0, floor_y, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5],
    ));
    for i in 0..segs {
        let a = (i as f32 / segs as f32) * TAU;
        let (s, c) = a.sin_cos();
        vertices.push(Vertex::new(
            [c * inner_r, floor_y, s * inner_r],
            [0.0, 1.0, 0.0],
            [0.5 + 0.25 * c, 0.5 + 0.25 * s],
        ));
        vertices.push(Vertex::new(
            [c * outer_r, floor_y + 1.35, s * outer_r],
            [-c * 0.45, 0.89, -s * 0.45],
            [0.5 + 0.5 * c, 0.5 + 0.5 * s],
        ));
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        let in0 = (1 + i * 2) as u16;
        let out0 = in0 + 1;
        let in1 = (1 + next * 2) as u16;
        let out1 = in1 + 1;
        // Counter-clockwise +Y upward normals (`cross(in1 - center, in0 - center)` points +Y).
        indices.extend_from_slice(&[0, in1, in0]);
        indices.extend_from_slice(&[in0, in1, out1, in0, out1, out0]);
    }
    MeshData::new(vertices, indices)
}

#[cfg(feature = "compute")]
struct ClothBenchReport {
    step_only: Stats,
    step_and_draw_sub1: Stats,
    step_and_draw_sub2: Stats,
    step_and_draw_sub4: Stats,
    full_compute: Stats,
}

#[cfg(feature = "compute")]
fn bench_compute_particles_and_cloth(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<ClothBenchReport, Box<dyn Error>> {
    const COMPUTE_PARTICLES: u32 = 1_048_576;
    let mut composer = EffectComposer::with_config(
        &gpu.device,
        target.width(),
        target.height(),
        target.formats().samples,
        PostProcessConfig::new(),
    );
    let hdr_formats = composer.hdr_formats();

    let mut phys = PhysicsWorld::new();
    let bowl = Arc::new(build_synthetic_concave_bowl(3.2, 6.0, -1.75, 24));
    phys.add_body(RigidBody::fixed(PhysicsShape::trimesh(bowl)));
    phys.add_body(
        RigidBody::fixed(PhysicsShape::sphere(0.38)).with_position(Vec3::new(-0.25, -0.15, 0.35)),
    );
    for k in 0..12_u32 {
        let x = -2.2 + (k as f32) * 0.4;
        phys.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::splat(0.24)), 2.0)
                .with_position(Vec3::new(x, -1.1, -0.6)),
        );
    }
    let _ = phys.step(1.0 / 60.0);

    let p_params = GpuParticleParams::new()
        .with_emitter(Vec3::new(0.4, 0.9, -1.2), 5.0)
        .with_attractor(Vec3::new(0.7, 0.6, -0.7), 4.0)
        .with_curl(5.0, 0.48)
        .with_point_size(0.0042)
        .with_floor_y(Some(-1.73))
        .with_additive(true);
    let mut particles =
        GpuParticleSystem::try_new(&gpu.device, hdr_formats, COMPUTE_PARTICLES, p_params)
            .ok_or("GpuParticleSystem::try_new returned None")?;

    let c_params = ClothParams::new()
        .with_wind(Vec3::new(6.5, 0.6, -1.5), 1.4)
        .with_springs(420.0, 2.55);
    let mut cloth = GpuSpringCloth::try_new(
        &gpu.device,
        hdr_formats,
        48,
        32,
        Vec2::new(2.5, 1.46),
        ClothPins::LeftFlagpole,
        c_params,
    )
    .ok_or("GpuSpringCloth::try_new returned None")?;

    particles.sync_physics_world(&gpu.device, &gpu.queue, &phys);
    cloth.sync_physics_world(&gpu.device, &gpu.queue, &phys);

    let dt = 1.0_f32 / 60.0;
    let mut clock = 0.0_f32;
    let camera = PerspectiveCamera::new(0.80, target.aspect(), 0.2, 80.0)
        .look_at(Vec3::new(0.4, 1.6, 7.2), Vec3::new(0.0, -0.3, 0.0));
    let lighting = Lighting::default();

    for _ in 0..GPU_WARMUP_FRAMES {
        clock += dt;
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-compute-warmup"),
            });
        particles.step(&gpu.queue, &mut enc, dt, clock, None);
        cloth.step(&gpu.queue, &mut enc, dt, clock);
        {
            let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            cloth.draw_with_lighting(&gpu.queue, &mut pass, &camera, &lighting);
            particles.draw(&gpu.queue, &mut pass, &camera);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &camera, target);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    }

    let mut cloth_only_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for _ in 0..GPU_SAMPLE_FRAMES {
        clock += dt;
        let t0 = Instant::now();
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-cloth-only"),
            });
        cloth.step(&gpu.queue, &mut enc, dt, clock);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        cloth_only_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let mut measure_cloth_subdiv = |subdiv: u32| -> Result<Stats, Box<dyn Error>> {
        cloth.set_params(c_params.with_render_subdivision(subdiv));
        for _ in 0..4 {
            clock += dt;
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench-cloth-subdiv-warmup"),
                });
            cloth.step(&gpu.queue, &mut enc, dt, clock);
            {
                let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
                cloth.draw_with_lighting(&gpu.queue, &mut pass, &camera, &lighting);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        let mut samples = Vec::with_capacity(GPU_SAMPLE_FRAMES);
        for _ in 0..GPU_SAMPLE_FRAMES {
            clock += dt;
            let t0 = Instant::now();
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench-cloth-subdiv"),
                });
            cloth.step(&gpu.queue, &mut enc, dt, clock);
            {
                let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
                cloth.draw_with_lighting(&gpu.queue, &mut pass, &camera, &lighting);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
            samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        Ok(Stats::from_samples(&samples))
    };
    let step_and_draw_sub1 = measure_cloth_subdiv(1)?;
    let step_and_draw_sub2 = measure_cloth_subdiv(2)?;
    let step_and_draw_sub4 = measure_cloth_subdiv(4)?;
    cloth.set_params(c_params);

    let mut full_compute_ms = Vec::with_capacity(GPU_SAMPLE_FRAMES);
    for _ in 0..GPU_SAMPLE_FRAMES {
        clock += dt;
        let t0 = Instant::now();
        particles.sync_physics_world(&gpu.device, &gpu.queue, &phys);
        cloth.sync_physics_world(&gpu.device, &gpu.queue, &phys);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-compute-full"),
            });
        particles.step(&gpu.queue, &mut enc, dt, clock, None);
        cloth.step(&gpu.queue, &mut enc, dt, clock);
        {
            let mut pass = composer.begin_hdr(&mut enc, wgpu::Color::BLACK);
            cloth.draw_with_lighting(&gpu.queue, &mut pass, &camera, &lighting);
            particles.draw(&gpu.queue, &mut pass, &camera);
        }
        composer.encode_post(&gpu.device, &gpu.queue, &mut enc, &camera, target);
        gpu.queue.submit([enc.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        full_compute_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    Ok(ClothBenchReport {
        step_only: Stats::from_samples(&cloth_only_ms),
        step_and_draw_sub1,
        step_and_draw_sub2,
        step_and_draw_sub4,
        full_compute: Stats::from_samples(&full_compute_ms),
    })
}

fn build_synthetic_200_body_physics_world(
    bowl: &Arc<MeshData>,
) -> (PhysicsWorld, relic_physics::RigidBodyId) {
    let mut world = PhysicsWorld::new().with_solver_iterations(10, 4);

    // 1. Static concave TriMesh bowl + safety floor + 4 perimeter static walls (`6` static bodies).
    world.add_body(RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(bowl))));
    world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(14.0, 0.5, 14.0)))
            .with_position(Vec3::new(0.0, -2.25, 0.0)),
    );
    for (wx, wz, hx, hz) in [
        (7.5, 0.0, 0.4, 7.5),
        (-7.5, 0.0, 0.4, 7.5),
        (0.0, 7.5, 7.5, 0.4),
        (0.0, -7.5, 7.5, 0.4),
    ] {
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(hx, 2.5, hz)))
                .with_position(Vec3::new(wx, 0.0, wz)),
        );
    }

    // 2. 16 stacked 6-tier box columns (`96` dynamic boxes with persistent 4-point SAT contacts).
    for col in 0..16_u32 {
        let ring = (col / 8) as f32;
        let a = ((col % 8) as f32 / 8.0) * TAU + ring * 0.39;
        let r = 1.35 + ring * 1.15;
        let bx = a.cos() * r;
        let bz = a.sin() * r;
        for tier in 0..6_u32 {
            let y = -1.52 + (tier as f32) * 0.46;
            let rot = Quat::from_rotation_y((tier as f32) * 0.25 + a);
            world.add_body(
                RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.26, 0.22, 0.26)), 1.8)
                    .with_position(Vec3::new(bx, y, bz))
                    .with_rotation(rot)
                    .with_friction(0.62)
                    .with_restitution(0.12),
            );
        }
    }

    // 3. 56 dynamic spheres + 38 dynamic capsules raining and colliding (`94` dynamic bodies).
    for i in 0..56_u32 {
        let a = (i as f32) * 2.399_963_1;
        let r = 0.4 + 2.4 * ((i as f32) / 56.0).sqrt();
        let y = 0.4 + ((i % 7) as f32) * 0.42;
        let vel = Vec3::new(-a.cos() * 3.2, -1.5, -a.sin() * 3.2);
        world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.21), 1.4)
                .with_position(Vec3::new(a.cos() * r, y, a.sin() * r))
                .with_velocity(vel)
                .with_restitution(0.45)
                .with_friction(0.48),
        );
    }
    for i in 0..38_u32 {
        let a = (i as f32) * 1.91;
        let r = 0.7 + 2.3 * ((i as f32) / 38.0);
        let y = 1.2 + ((i % 5) as f32) * 0.48;
        world.add_body(
            RigidBody::dynamic(PhysicsShape::capsule(0.16, 0.22), 1.6)
                .with_position(Vec3::new(a.cos() * r, y, a.sin() * r))
                .with_rotation(Quat::from_rotation_x(0.5 * (i as f32)))
                .with_restitution(0.32)
                .with_friction(0.52),
        );
    }

    // 4. Jointed pendulum + motorized hinge (`4` bodies -> `6 + 96 + 94 + 4 = 200` bodies total!).
    let anchor = world.add_body(
        RigidBody::fixed(PhysicsShape::sphere(0.12)).with_position(Vec3::new(0.0, 2.8, 0.0)),
    );
    let bob = world.add_body(
        RigidBody::dynamic(PhysicsShape::sphere(0.36), 8.5)
            .with_position(Vec3::new(1.85, 2.1, 0.2))
            .with_can_sleep(false),
    );
    world.add_distance_joint(DistanceJoint::rod(anchor, Vec3::ZERO, bob, Vec3::ZERO, 2.0));

    let post = world.add_body(
        RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.12, 0.8, 0.12)))
            .with_position(Vec3::new(-1.8, -0.95, 0.0)),
    );
    let paddle = world.add_body(
        RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.65, 0.35, 0.10)), 3.0)
            .with_position(Vec3::new(-1.03, -0.95, 0.0))
            .with_can_sleep(false),
    );
    world.add_hinge_joint(
        HingeJoint::new(
            post,
            Vec3::new(0.12, 0.0, 0.0),
            Vec3::Y,
            paddle,
            Vec3::new(-0.65, 0.0, 0.0),
            Vec3::Y,
        )
        .with_motor(2.2, 8.0),
    );

    (world, bob)
}

fn bench_cpu_physics_world(contact_refresh: ContactRefresh) -> (Stats, usize, u64) {
    let dt = 1.0_f32 / 60.0;
    let bowl = Arc::new(build_synthetic_concave_bowl(3.4, 6.8, -1.75, 32));

    // Warmup run.
    let (mut warm_world, _) = build_synthetic_200_body_physics_world(&bowl);
    warm_world.contact_refresh = contact_refresh;
    let body_count = warm_world.body_count();
    for _ in 0..PHYSICS_STEPS_PER_TRIAL {
        black_box(warm_world.step(black_box(dt)));
    }

    let mut trial_us_per_step = Vec::with_capacity(PHYSICS_TRIALS);
    let mut checksum = 0_u64;

    for trial in 0..PHYSICS_TRIALS {
        let (mut world, bob) = build_synthetic_200_body_physics_world(&bowl);
        world.contact_refresh = contact_refresh;
        let t0 = Instant::now();
        for _ in 0..PHYSICS_STEPS_PER_TRIAL {
            black_box(world.step(black_box(dt)));
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        trial_us_per_step.push(elapsed_us / (PHYSICS_STEPS_PER_TRIAL as f64));

        if trial == 0
            && let Some(b) = world.body(bob)
        {
            checksum = u64::from(b.position.x.to_bits())
                ^ (u64::from(b.position.y.to_bits()) << 16)
                ^ (u64::from(b.position.z.to_bits()) << 32);
        }
    }

    (
        Stats::from_samples(&trial_us_per_step),
        body_count,
        checksum,
    )
}

fn bench_cpu_sah_bvh_raycast() -> (Stats, usize, usize) {
    // 64 radial x 80 tubular = 5,120 quads = 10,240 triangles (general procedural MeshData).
    let mesh = TorusGeometry::new(1.05, 0.36, 64, 80).to_mesh_data();
    let bvh = mesh.bvh();
    let tri_count = bvh.triangle_count();

    let mut rays = Vec::with_capacity(BVH_RAY_COUNT);
    for i in 0..BVH_RAY_COUNT {
        let fi = i as f32;
        let theta = fi * 2.399_963_1;
        let z = 1.0 - 2.0 * ((fi + 0.5) / (BVH_RAY_COUNT as f32));
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let origin = Vec3::new(theta.cos() * r_xy, z * r_xy, theta.sin()) * 3.1;

        let target_angle = (fi * 0.618_034).fract() * TAU;
        let target_r = 0.20 + 1.45 * ((i * 73) % 97) as f32 / 96.0;
        let target_z = (((i * 37) % 53) as f32 / 52.0 - 0.5) * 0.85;
        let target = Vec3::new(
            target_angle.cos() * target_r,
            target_angle.sin() * target_r,
            target_z,
        );
        let dir = (target - origin).normalize_or(Vec3::NEG_Z);
        rays.push(Ray::new(origin, dir));
    }

    let mut hit_count = 0_usize;
    for _ in 0..BVH_WARMUP_PASSES {
        let mut hits = 0_usize;
        for ray in &rays {
            if bvh
                .raycast(&mesh.vertices, &mesh.indices, black_box(ray), false)
                .is_some()
            {
                hits += 1;
            }
        }
        hit_count = black_box(hits);
    }

    let mut ns_per_ray = Vec::with_capacity(BVH_SAMPLE_PASSES);
    for _ in 0..BVH_SAMPLE_PASSES {
        let mut dist_acc = 0.0_f32;
        let t0 = Instant::now();
        for ray in &rays {
            if let Some(hit) = bvh.raycast(&mesh.vertices, &mesh.indices, black_box(ray), false) {
                dist_acc += hit.distance;
            }
        }
        let elapsed_ns = t0.elapsed().as_secs_f64() * 1_000_000_000.0;
        black_box(dist_acc);
        ns_per_ray.push(elapsed_ns / (BVH_RAY_COUNT as f64));
    }

    (Stats::from_samples(&ns_per_ray), tri_count, hit_count)
}

const SCATTER_COUNT: usize = 50_000;
const SCATTER_PICKS: usize = 2_000;

/// What changes in the scatter between frames.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScatterMotion {
    Still,
    /// Every prop bobs: all instances are rewritten, or every mesh node is moved.
    EveryProp,
    /// The parent of the props slides: no instance is rewritten.
    Parent,
}

/// Applies `motion` to the scatter under `root` for `frame`.
fn animate_scatter(scene: &mut Scene, root: NodeId, motion: ScatterMotion, frame: usize) {
    let t = frame as f32 * 0.1;
    let lift = |i: usize| 0.7 + 0.3 * (t + i as f32 * 0.37).sin();
    match motion {
        ScatterMotion::Still => {}
        ScatterMotion::Parent => {
            if let Some(transform) = scene.transform_mut(root) {
                transform.position.x = t.sin();
            }
        }
        ScatterMotion::EveryProp => {
            if let Some(mesh) = scene.instanced_mesh_mut(root) {
                mesh.update_matrices(|i, matrix| matrix.w_axis.y = lift(i));
                return;
            }
            if let Some(batch) = scene.batched_mesh_mut(root) {
                for i in 0..batch.instance_count() {
                    if let Some(mut matrix) = batch.matrix_at(i) {
                        matrix.w_axis.y = lift(i);
                        batch.set_matrix_at(i, matrix);
                    }
                }
                return;
            }
            let props: Vec<NodeId> = scene.meshes().iter().skip(1).map(|m| m.node).collect();
            for (i, node) in props.into_iter().enumerate() {
                if let Some(transform) = scene.transform_mut(node) {
                    transform.position.y = lift(i);
                }
            }
        }
    }
}

/// How [`scatter_scene`] holds its props.
#[derive(Clone, Copy)]
enum Scatter {
    /// Boxes in one [`InstancedMesh`] node.
    Instanced,
    /// Four geometries in one [`BatchedMesh`] node.
    Batched,
    /// One [`Mesh`] node per prop under a group: boxes, or the four geometries when `mixed`.
    Meshes { mixed: bool },
}

/// `SCATTER_COUNT` props over a lit, shadowed floor, held as `scatter` says, with a camera
/// standing in the field. Returns the node that holds the props.
fn scatter_scene(scatter: Scatter) -> (Scene, Camera, NodeId) {
    let mut scene = Scene::new().with_directional_light(
        DirectionalLight::new(Vec3::new(-0.5, 0.8, 0.3), 1.2).with_cast_shadow(true),
    );
    scene.add_mesh(
        Mesh::new(
            PlaneGeometry::new(600.0, 600.0),
            StandardMaterial::dielectric_hex(0x8a8f99, 0.7),
        )
        .with_cast_shadow(false),
    );
    let geometries = [
        BoxGeometry::new(0.5, 1.4, 0.5),
        CapsuleGeometry::new(0.3, 0.8, 4, 12),
        CylinderGeometry::new(0.3, 0.3, 1.4, 16),
        ConeGeometry::new(0.5, 1.4, 16),
    ];
    let geometry_of = |i: usize| ((hash(i as i32, 5) * 4.0) as usize).min(3);
    let material = StandardMaterial::dielectric_hex(0xd0d4dc, 0.5);
    let placement = |i: usize| {
        let k = i as i32;
        Transform::from_xyz((hash(k, 0) - 0.5) * 500.0, 0.7, (hash(k, 2) - 0.5) * 500.0)
            .with_rotation(Quat::from_rotation_y(hash(k, 3) * TAU))
    };
    let root = match scatter {
        Scatter::Instanced => scene.add_instanced_mesh(InstancedMesh::from_transforms(
            geometries[0].clone(),
            material,
            (0..SCATTER_COUNT).map(placement),
        )),
        Scatter::Batched => {
            let mut batch = BatchedMesh::from_geometries(geometries, material);
            for i in 0..SCATTER_COUNT {
                batch.add_instance(geometry_of(i) as u32, placement(i).local_matrix());
            }
            scene.add_batched_mesh(batch)
        }
        Scatter::Meshes { mixed } => {
            let group = scene.add_group("props", Transform::IDENTITY);
            for i in 0..SCATTER_COUNT {
                let geometry = &geometries[if mixed { geometry_of(i) } else { 0 }];
                scene.add_mesh_to(
                    group,
                    Mesh::new(geometry.clone(), material).with_transform(placement(i)),
                );
            }
            group
        }
    };
    let camera = Camera::perspective(
        Vec3::new(0.0, 14.0, 60.0),
        Vec3::new(0.0, 0.0, -20.0),
        Vec3::Y,
        0.9,
        RETINA_WIDTH as f32 / RETINA_HEIGHT as f32,
        0.1,
        900.0,
    );
    (scene, camera, root)
}

/// Time of one `Scene::pick_screen` over a grid of screen positions, and how many rays hit.
fn bench_scatter_pick(scene: &Scene, camera: &Camera) -> (Stats, usize) {
    let (width, height) = (RETINA_WIDTH as f32, RETINA_HEIGHT as f32);
    let pick = |i: usize| {
        let (sx, sy) = (hash(i as i32, 20) * width, hash(i as i32, 21) * height);
        scene.pick_screen(black_box(camera), sx, sy, width, height)
    };
    let mut hits = 0;
    let mut us_per_ray = Vec::with_capacity(BVH_SAMPLE_PASSES);
    for pass in 0..BVH_WARMUP_PASSES + BVH_SAMPLE_PASSES {
        let t0 = Instant::now();
        hits = (0..SCATTER_PICKS).filter(|i| pick(*i).is_some()).count();
        if pass >= BVH_WARMUP_PASSES {
            us_per_ray.push(t0.elapsed().as_secs_f64() * 1_000_000.0 / SCATTER_PICKS as f64);
        }
    }
    (Stats::from_samples(&us_per_ray), black_box(hits))
}

/// Which deforming-mesh pass fills the frame of benchmark 10.
#[derive(Clone, Copy)]
enum Deforming {
    Skinned,
    Vat,
}

/// A `6 × 4` wall of skinned spheres or VAT sheets that fills the view, under an ambient light
/// and one shadowed sun.
fn deforming_scene(kind: Deforming) -> (Scene, Camera) {
    let mut scene = Scene::new()
        .with_background(0x0b1020)
        .with_ambient_light(AmbientLight::new(0xb8c8ff, 0.2))
        .with_directional_light(
            DirectionalLight::new(Vec3::new(-0.4, 0.6, 0.7), 2.0).with_cast_shadow(true),
        );
    let material = StandardMaterial::from_hex(0xd8c8a8).with_roughness(0.5);
    let (cols, rows) = (32_u32, 32_u32);
    let bounds = relic_core::Aabb::new(Vec3::new(-1.0, -1.0, -0.2), Vec3::new(1.0, 1.0, 0.2));
    let wave: Vec<Vec3> = (0..rows * cols)
        .map(|i| {
            let (u, v) = ((i % cols) as f32 / 31.0, (i / cols) as f32 / 31.0);
            // Rows run top to bottom so the sheet faces the camera.
            Vec3::new(
                u * 2.0 - 1.0,
                1.0 - v * 2.0,
                0.2 * (u * TAU).sin() * (v * TAU).cos(),
            )
        })
        .collect();
    let sheet = scene.add_texture(pack_vat_position_texture(cols, rows, bounds, &wave));
    for i in 0..24 {
        let at = Vec3::new((i % 6) as f32 * 2.0 - 5.0, (i / 6) as f32 * 2.0 - 3.0, 0.0);
        match kind {
            Deforming::Skinned => {
                // No joints: the palette is identity, so the mesh is placed by its vertices.
                let mut mesh = sphere_mesh(1.0, 48, 64);
                for vertex in &mut mesh.vertices {
                    vertex.pos = (Vec3::from(vertex.pos) + at).to_array();
                }
                let count = mesh.vertices.len();
                scene.add_skinned_mesh(
                    SkinnedMesh::new(
                        mesh,
                        vec![[0; 4]; count],
                        vec![[1.0, 0.0, 0.0, 0.0]; count],
                        Skeleton::new(Vec::new(), Vec::new()),
                        material,
                    )
                    .with_frustum_culled(false),
                );
            }
            Deforming::Vat => {
                let source = VatSource::from_texture(sheet, cols, rows, bounds);
                scene.add_vat_mesh(
                    VatMesh::new(source, material)
                        .with_subdivision(4)
                        .with_position(at),
                );
            }
        }
    }
    let aspect = RETINA_WIDTH as f32 / RETINA_HEIGHT as f32;
    let camera = PerspectiveCamera::new(0.82, aspect, 0.2, 60.0)
        .look_at(Vec3::new(0.0, 0.0, 9.0), Vec3::ZERO)
        .into_camera();
    (scene, camera)
}

/// Benchmark 10: the skinned frame and the VAT frame.
fn bench_deforming_meshes(
    gpu: &GpuContext,
    target: &OffscreenTarget,
) -> Result<(), Box<dyn Error>> {
    for (label, kind) in [
        (
            "10. 24 skinned spheres, 1 shadowed sun + PostFX   ",
            Deforming::Skinned,
        ),
        (
            "10b. 24 bicubic VAT sheets, 1 shadowed sun + Post ",
            Deforming::Vat,
        ),
    ] {
        let (scene, camera) = deforming_scene(kind);
        let ms = bench_scene_frame(gpu, target, &scene, &camera, true)?;
        println!(
            "{label}: median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
            ms.median, ms.mean, ms.p90
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!(
        "=== Relic Engine Benchmark Suite ({}x{}, 4x MSAA, HDR EffectComposer ON) ===",
        RETINA_WIDTH, RETINA_HEIGHT
    );

    // `--cpu-only` skips every GPU workload, for quick physics and raycast iterations.
    let cpu_only = std::env::args().any(|arg| arg == "--cpu-only");
    // `--skinned-vat-only` runs benchmark 10 alone.
    if std::env::args().any(|arg| arg == "--skinned-vat-only") {
        let gpu = GpuContext::headless()?;
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, RETINA_WIDTH, RETINA_HEIGHT, formats);
        return bench_deforming_meshes(&gpu, &target);
    }

    #[cfg(feature = "compute")]
    let gpu_res = GpuContext::headless_compute();
    #[cfg(not(feature = "compute"))]
    let gpu_res = GpuContext::headless();

    let mut splat_report = None;
    match gpu_res {
        Ok(_) if cpu_only => println!("GPU benchmarks skipped: --cpu-only"),
        Ok(gpu) => {
            let info = gpu.adapter.get_info();
            println!(
                "Adapter: {} ({:?}, {:?})",
                info.name, info.backend, info.device_type
            );
            let target = OffscreenTarget::new(
                &gpu.device,
                RETINA_WIDTH,
                RETINA_HEIGHT,
                TargetFormats::default(),
            );

            let (post_ms, pbr_ms) = bench_postfx_and_128_light_pbr(&gpu, &target)?;
            println!(
                "1. EffectComposer HDR PostFX (SSAO+Bloom+FXAA+Out) : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame | min {:8.3} ms",
                post_ms.median, post_ms.mean, post_ms.p90, post_ms.min
            );
            println!(
                "2. 128-Light PBR Grid (196 meshes, 9 shadows)+Post : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                pbr_ms.median, pbr_ms.mean, pbr_ms.p90
            );
            let unculled_ms = bench_pbr_frame(&gpu, &target, 125, false)?;
            println!(
                "   ├─ Same frame with light culling off            : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                unculled_ms.median, unculled_ms.mean, unculled_ms.p90
            );
            let few_ms = bench_pbr_frame(&gpu, &target, 0, true)?;
            println!(
                "   └─ Same frame with 3 lights, 2 of them culled   : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                few_ms.median, few_ms.mean, few_ms.p90
            );
            // The same frame with the spot casting a shadow too, then with light shafts from both.
            let (mut shaft_scene, shaft_camera, _) = build_synthetic_128_light_pbr_scene(0);
            for spot in shaft_scene.spot_lights_mut() {
                spot.cast_shadow = true;
            }
            let taa = pbr_bench_postfx().with_taa(TaaConfig::new());
            for (label, fx) in [
                ("Spot shadow on (shafts baseline) ", pbr_bench_postfx()),
                ("TAA instead of FXAA, still camera", taa),
                (
                    "Light shafts from sun + spot     ",
                    pbr_bench_postfx().with_light_shafts(LightShaftConfig::new()),
                ),
            ] {
                let (mut scene, camera) = (&shaft_scene, &shaft_camera);
                let ms =
                    bench_animated_frame(&gpu, &target, &mut scene, camera, true, fx, |_, _| {})?;
                println!(
                    "      · {label}            : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                    ms.median, ms.mean, ms.p90
                );
            }
            for (label, load) in [
                (
                    "with a ground mirror (1 view)       ",
                    OffscreenLoad::Mirror,
                ),
                (
                    "with a 1024² render target (1 view) ",
                    OffscreenLoad::Target,
                ),
                ("with a 256 px probe (6 views/frame) ", OffscreenLoad::Probe),
            ] {
                let ms = bench_offscreen_frame(&gpu, &target, load)?;
                println!(
                    "      · 3 lights {label}: median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                    ms.median, ms.mean, ms.p90
                );
            }

            let points_ms = bench_250k_points_pass(&gpu, &target)?;
            println!(
                "3. 250k PointsPass Particle Cloud + HDR PostFX     : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                points_ms.median, points_ms.mean, points_ms.p90
            );

            #[cfg(feature = "compute")]
            {
                let rep = bench_compute_particles_and_cloth(&gpu, &target)?;
                println!(
                    "4. Compute (1.05M particles + 48x32 cloth) + Post  : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                    rep.full_compute.median, rep.full_compute.mean, rep.full_compute.p90
                );
                println!(
                    "   ├─ Isolated GpuSpringCloth PBD (6 substeps)     : median {:8.3} ms/step  | mean {:8.3} ms/step  | p90 {:8.3} ms/step",
                    rep.step_only.median, rep.step_only.mean, rep.step_only.p90
                );
                println!(
                    "   ├─ Isolated Cloth PBD+Draw subdiv=1 ( 2,914 tri): median {:8.3} ms/step  | mean {:8.3} ms/step  | p90 {:8.3} ms/step",
                    rep.step_and_draw_sub1.median,
                    rep.step_and_draw_sub1.mean,
                    rep.step_and_draw_sub1.p90
                );
                println!(
                    "   ├─ Isolated Cloth PBD+Draw subdiv=2 (11,656 tri): median {:8.3} ms/step  | mean {:8.3} ms/step  | p90 {:8.3} ms/step",
                    rep.step_and_draw_sub2.median,
                    rep.step_and_draw_sub2.mean,
                    rep.step_and_draw_sub2.p90
                );
                println!(
                    "   └─ Isolated Cloth PBD+Draw subdiv=4 (46,624 tri): median {:8.3} ms/step  | mean {:8.3} ms/step  | p90 {:8.3} ms/step",
                    rep.step_and_draw_sub4.median,
                    rep.step_and_draw_sub4.mean,
                    rep.step_and_draw_sub4.p90
                );
            }
            #[cfg(not(feature = "compute"))]
            println!(
                "4. Compute (1.05M particles + 48x32 cloth)         : skipped (enable --features compute)"
            );

            splat_report = Some(bench_1m_splat_pass(&gpu, &target)?);
            bench_deforming_meshes(&gpu, &target)?;
        }
        Err(err) => println!("GPU benchmarks skipped: {err}"),
    }

    for (label, contact_refresh) in [
        ("5. CPU PhysicsWorld", ContactRefresh::MovedBodies),
        ("5b. ..contacts every substep", ContactRefresh::EverySubstep),
    ] {
        let (phys_us, body_count, phys_checksum) = bench_cpu_physics_world(contact_refresh);
        println!(
            "{label} ({body_count} bodies, 300 steps=1200 sub): median {:8.2} us/step | mean {:8.2} us/step | p90 {:8.2} us/step (checksum={phys_checksum:#018x})",
            phys_us.median, phys_us.mean, phys_us.p90
        );
    }

    let (bvh_ns, tri_count, bvh_hits) = bench_cpu_sah_bvh_raycast();
    println!(
        "6. CPU SAH BVH Raycast (10k rays vs {}-tri mesh): median {:8.2} ns/ray  | mean {:8.2} ns/ray  | p90 {:8.2} ns/ray  (hits={}/{})",
        tri_count, bvh_ns.median, bvh_ns.mean, bvh_ns.p90, bvh_hits, BVH_RAY_COUNT
    );

    for (label, scatter) in [
        ("8. 50k scatter, one InstancedMesh node", Scatter::Instanced),
        (
            "8b. ..one Mesh node per prop          ",
            Scatter::Meshes { mixed: false },
        ),
        ("9. 50k mixed, one BatchedMesh node    ", Scatter::Batched),
        (
            "9b. ..one Mesh node per prop          ",
            Scatter::Meshes { mixed: true },
        ),
    ] {
        let (mut scene, camera, root) = scatter_scene(scatter);
        let (pick_us, hits) = bench_scatter_pick(&scene, &camera);
        println!(
            "{label} pick_screen: median {:8.3} us/ray  | mean {:8.3} us/ray  | p90 {:8.3} us/ray  (hits={hits}/{SCATTER_PICKS})",
            pick_us.median, pick_us.mean, pick_us.p90
        );
        if let (Ok(gpu), false) = (GpuContext::headless(), cpu_only) {
            let target = OffscreenTarget::new(
                &gpu.device,
                RETINA_WIDTH,
                RETINA_HEIGHT,
                TargetFormats::default(),
            );
            for (what, motion) in [
                ("├─ full PBR + shadow frame, still  ", ScatterMotion::Still),
                (
                    "├─ ..every prop moving each frame  ",
                    ScatterMotion::EveryProp,
                ),
                ("└─ ..their parent moving each frame", ScatterMotion::Parent),
            ] {
                let mut scene = &mut scene;
                let frame = bench_animated_frame(
                    &gpu,
                    &target,
                    &mut scene,
                    &camera,
                    true,
                    pbr_bench_postfx(),
                    |scene, frame| animate_scatter(scene, root, motion, frame),
                )?;
                println!(
                    "   {what}             : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
                    frame.median, frame.mean, frame.p90
                );
            }
        }
    }

    if let Some(splats) = splat_report {
        println!(
            "7. 1M SplatPass anisotropic splats, still camera   : median {:8.3} ms/frame | mean {:8.3} ms/frame | p90 {:8.3} ms/frame",
            splats.still_frame.median, splats.still_frame.mean, splats.still_frame.p90
        );
        println!(
            "   ├─ Re-sort on the CPU (radix sort + upload)     : median {:8.3} ms/sort  | mean {:8.3} ms/sort  | p90 {:8.3} ms/sort",
            splats.cpu_sort.median, splats.cpu_sort.mean, splats.cpu_sort.p90
        );
        match splats.gpu_sort {
            Some(sort) => println!(
                "   └─ Re-sort on the GPU (16-bit counting sort)    : median {:8.3} ms/sort  | mean {:8.3} ms/sort  | p90 {:8.3} ms/sort",
                sort.median, sort.mean, sort.p90
            ),
            None => println!(
                "   └─ Re-sort on the GPU                           : skipped (needs --features compute and a device that supports it)"
            ),
        }
    }

    Ok(())
}
