//! Compares the prefiltered specular and irradiance cubes of an environment with a small, very
//! bright light against integrals summed over every texel on the CPU.
//!
//! The same images reach a reflection probe as six captured faces.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

use std::f32::consts::{PI, TAU};

use glam::Vec3;

use super::{
    CUBE_FACES, CubeProbe, IBL_FORMAT, IBL_IRRADIANCE_SIZE, IBL_SPECULAR_MIPS, IBL_SPECULAR_SIZE,
    IblCache, IblEnvironment, ProbeBaker, f32_to_f16_clamped,
};
use crate::{GpuContext, OffscreenTarget, TargetFormats};

#[path = "../../tests/ibl_support/mod.rs"]
mod support;
use support::{hdr_formats, hdr_target, read_hdr};

const SKY: f32 = 0.5;
const LAMP: f32 = 4000.0;

/// An equirectangular image.
struct Equirect {
    width: u32,
    height: u32,
    texels: Vec<f32>,
}

impl Equirect {
    /// The image of `radiance(direction)` at the texel centres.
    fn new(width: u32, height: u32, radiance: impl Fn(Vec3) -> f32) -> Self {
        let mut image = Self {
            width,
            height,
            texels: Vec::new(),
        };
        let columns: Vec<_> = (0..width)
            .map(|x| image.dir(x as f32 + 0.5, height as f32 * 0.5))
            .collect();
        for y in 0..height {
            let (sin, cos) = ((y as f32 + 0.5) / height as f32 * PI).sin_cos();
            let row = columns.iter().map(|d| Vec3::new(d.x * sin, cos, d.z * sin));
            image.texels.extend(row.map(&radiance));
        }
        image
    }

    /// The direction of texel coordinates `(x, y)`.
    fn dir(&self, x: f32, y: f32) -> Vec3 {
        let phi = (x / self.width as f32 - 0.5) * TAU;
        let theta = y / self.height as f32 * PI;
        Vec3::new(
            phi.cos() * theta.sin(),
            theta.cos(),
            phi.sin() * theta.sin(),
        )
    }
}

/// The radiance of a black sky with a white lamp `radius` degrees in radius.
fn disc(toward: Vec3, radius: f32) -> impl Fn(Vec3) -> f32 {
    let toward = toward.normalize();
    // `Vec3::angle_between` loses small angles.
    let chord = 2.0 * (radius.to_radians() * 0.5).sin();
    move |d| if d.distance(toward) < chord { 1.0 } else { 0.0 }
}

/// The radiance of a constant sky with a lamp about two degrees across.
fn lamp(toward: Vec3) -> impl Fn(Vec3) -> f32 {
    let disc = disc(toward, 1.1);
    move |d| SKY + (LAMP - SKY) * disc(d)
}

fn smooth(d: Vec3) -> f32 {
    1.0 + 0.6 * d.y + 0.3 * d.x * d.z
}

/// Direction, radiance and relative solid angle of a piece of an environment.
type Sample = (Vec3, f32, f32);

/// One cube level read back: the direction and value of each texel.
type Level = Vec<(Vec3, f32)>;

struct Baked {
    /// Specular levels `0..IBL_SPECULAR_MIPS`.
    specular: Vec<Level>,
    irradiance: Level,
}

const READ_CUBE_WGSL: &str = r#"
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) face_level: vec2<u32>,
};

// The instance index carries the face and the level.
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: VsOut;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    out.face_level = vec2<u32>(ii % 6u, ii / 6u);
    return out;
}

@group(0) @binding(0) var cube: texture_cube<f32>;
@group(0) @binding(1) var cube_sampler: sampler;

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let s = in.uv.x * 2.0 - 1.0;
    let t = 1.0 - in.uv.y * 2.0;
    var d = vec3<f32>(-s, t, -1.0);
    switch in.face_level.x {
        case 0u: { d = vec3<f32>(1.0, t, -s); }
        case 1u: { d = vec3<f32>(-1.0, t, s); }
        case 2u: { d = vec3<f32>(s, 1.0, -t); }
        case 3u: { d = vec3<f32>(s, -1.0, t); }
        case 4u: { d = vec3<f32>(s, t, 1.0); }
        default: {}
    }
    return textureSampleLevel(cube, cube_sampler, d, f32(in.face_level.y));
}
"#;

fn cube_dir(face: u32, s: f32, t: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, t, -s),
        1 => Vec3::new(-1.0, t, s),
        2 => Vec3::new(s, 1.0, -t),
        3 => Vec3::new(s, -1.0, t),
        4 => Vec3::new(s, t, 1.0),
        _ => Vec3::new(-s, t, -1.0),
    }
    .normalize()
}

/// Reads every texel of `level` of a cubemap whose faces are `size` texels wide at that level.
fn read_level(gpu: &GpuContext, cube: &wgpu::TextureView, size: u32, level: u32) -> Level {
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("read-cube"),
            source: wgpu::ShaderSource::Wgsl(READ_CUBE_WGSL.into()),
        });
    let bgl = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("read-cube-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
    let pipeline_layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("read-cube-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("read-cube"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(hdr_formats().color.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
    let sampler = gpu.device.create_sampler(&Default::default());
    let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("read-cube"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(cube),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let mut texels = Vec::new();
    for face in 0..6 {
        let target = hdr_target(gpu, size, size);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("read-cube"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.resolve_view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: Default::default(),
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let instance = level * 6 + face;
            pass.draw(0..3, instance..instance + 1);
        }
        gpu.queue.submit([encoder.finish()]);
        for (i, px) in read_hdr(gpu, &target).iter().enumerate() {
            let s = ((i as u32 % size) as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let t = 1.0 - ((i as u32 / size) as f32 + 0.5) / size as f32 * 2.0;
            texels.push((cube_dir(face, s, t), px[0]));
        }
    }
    texels
}

fn read_environment(gpu: &GpuContext, env: &IblEnvironment) -> Baked {
    Baked {
        specular: (0..IBL_SPECULAR_MIPS)
            .map(|mip| read_level(gpu, env.prefiltered_view(), IBL_SPECULAR_SIZE >> mip, mip))
            .collect(),
        irradiance: read_level(gpu, env.irradiance_view(), IBL_IRRADIANCE_SIZE, 0),
    }
}

/// Filters the equirectangular `image` and reads its cubes back texel for texel.
fn bake_equirect(gpu: &GpuContext, cache: &mut IblCache, image: &Equirect) -> Baked {
    let rgb: Vec<[f32; 3]> = image.texels.iter().map(|&v| [v; 3]).collect();
    let env = cache.bake_equirectangular(&gpu.device, &gpu.queue, image.width, image.height, &rgb);
    read_environment(gpu, &env)
}

/// Filters `radiance(direction)` as a reflection probe that captured it on `size`-pixel faces, and
/// returns the captured texels as well.
fn bake_probe(gpu: &GpuContext, size: u32, radiance: impl Fn(Vec3) -> f32) -> (Baked, Vec<Sample>) {
    let mut cache = IblCache::new(&gpu.device);
    cache.ensure_initialized(&gpu.queue);
    let baker = ProbeBaker::new(&gpu.device, &cache, IBL_FORMAT);
    let probe = CubeProbe::new(&gpu.device, &cache, &baker, size);
    let mut samples = Vec::with_capacity((size * size * CUBE_FACES) as usize);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for face in 0..CUBE_FACES {
        let camera = relic_core::CubeCamera::new(Vec3::ZERO).face_camera(face as usize);
        let to_world = camera.view_proj().inverse();
        let mut texels = Vec::with_capacity((size * size * 4) as usize);
        for i in 0..size * size {
            let x = ((i % size) as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let y = 1.0 - ((i / size) as f32 + 0.5) / size as f32 * 2.0;
            let near = to_world.project_point3(Vec3::new(x, y, 0.0));
            let far = to_world.project_point3(Vec3::new(x, y, 0.5));
            let dir = (far - near).normalize();
            let value = radiance(dir);
            let half = if value.is_finite() {
                f32_to_f16_clamped(value)
            } else {
                0x7c00
            };
            texels.extend([half; 4]);
            samples.push((dir, value, dir.abs().max_element().powi(3)));
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("probe-face"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 8),
                rows_per_image: Some(size),
            },
            texture.size(),
        );
        probe.encode_face_copy(&mut encoder, &texture, face);
    }
    probe.encode_bake(&mut encoder, &cache, &baker);
    gpu.queue.submit([encoder.finish()]);
    (read_environment(gpu, probe.env()), samples)
}

/// `sum(radiance * weight(cos)) / sum(weight(cos))` over the hemisphere around `n`.
fn integrate(image: &[Sample], n: Vec3, weight: impl Fn(f32) -> f32) -> f32 {
    let (mut sum, mut total) = (0.0_f64, 0.0_f64);
    for &(dir, radiance, solid_angle) in image {
        let cos = n.dot(dir);
        if cos > 0.0 {
            let w = f64::from(weight(cos) * solid_angle);
            sum += w * f64::from(radiance);
            total += w;
        }
    }
    (sum / total) as f32
}

/// Samples of an equirectangular `image`, `split` to a texel side, read with the bilinear filter
/// the GPU uses.
fn quadrature(image: &Equirect, split: u32) -> Vec<Sample> {
    let texel = |x: i32, y: i32| {
        let x = x.rem_euclid(image.width as i32) as u32;
        let y = y.clamp(0, image.height as i32 - 1) as u32;
        image.texels[(y * image.width + x) as usize]
    };
    let mut samples = Vec::with_capacity(image.texels.len() * (split * split) as usize);
    for j in 0..image.height * split {
        let y = (j as f32 + 0.5) / split as f32;
        for i in 0..image.width * split {
            let x = (i as f32 + 0.5) / split as f32;
            let (fx, fy) = ((x - 0.5).floor(), (y - 0.5).floor());
            let (tx, ty) = (x - 0.5 - fx, y - 0.5 - fy);
            let (x0, y0) = (fx as i32, fy as i32);
            let top = texel(x0, y0) * (1.0 - tx) + texel(x0 + 1, y0) * tx;
            let bottom = texel(x0, y0 + 1) * (1.0 - tx) + texel(x0 + 1, y0 + 1) * tx;
            samples.push((
                image.dir(x, y),
                top * (1.0 - ty) + bottom * ty,
                (y / image.height as f32 * PI).sin(),
            ));
        }
    }
    samples
}

/// The GGX lobe of `roughness` around the mirror direction, as a function of the cosine between
/// the normal and the light when the view is along the normal, times that cosine.
fn ggx_weight(roughness: f32) -> impl Fn(f32) -> f32 {
    let a2 = roughness.powi(4);
    move |cos| {
        let ndoth2 = (cos + 1.0) * 0.5;
        let d = ndoth2 * (a2 - 1.0) + 1.0;
        a2 / (d * d) * cos
    }
}

/// How far filtered texels are from their integrals; `+=` pools several environments.
#[derive(Clone, Copy, Debug, Default)]
struct Error {
    texels: f64,
    square: f64,
    reference_square: f64,
    worst: f32,
    peak: f32,
    sum: f64,
    reference_sum: f64,
}

impl std::ops::AddAssign for Error {
    fn add_assign(&mut self, other: Self) {
        self.texels += other.texels;
        self.square += other.square;
        self.reference_square += other.reference_square;
        self.worst = self.worst.max(other.worst);
        self.peak = self.peak.max(other.peak);
        self.sum += other.sum;
        self.reference_sum += other.reference_sum;
    }
}

impl Error {
    /// Root mean square error relative to the root mean square of the integrals.
    fn relative_rmse(&self) -> f64 {
        (self.square / self.reference_square).sqrt()
    }

    /// Largest error relative to the largest integral.
    fn relative_max(&self) -> f32 {
        self.worst / self.peak
    }

    /// Light over the whole sphere relative to that of the integrals.
    fn energy(&self) -> f64 {
        self.sum / self.reference_sum
    }

    fn psnr_db(&self) -> f64 {
        20.0 * f64::from(self.peak).log10() - 10.0 * (self.square / self.texels).log10()
    }

    fn report(&self) -> String {
        format!(
            "relative rmse {:.4}, relative max {:.4}, energy {:.4}, {:.1} dB",
            self.relative_rmse(),
            self.relative_max(),
            self.energy(),
            self.psnr_db()
        )
    }
}

fn compare(level: &Level, samples: &[Sample], weight: impl Fn(f32) -> f32 + Sync) -> Error {
    // At most this many texels are integrated, spread evenly over the level.
    const TEXELS: usize = 1536;
    let stride = level.len().div_ceil(TEXELS) | 1;
    let picked: Vec<_> = level.iter().step_by(stride).copied().collect();
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let weight = &weight;
    let reference: Vec<f32> = std::thread::scope(|scope| {
        let workers: Vec<_> = picked
            .chunks(picked.len().div_ceil(threads))
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|&(n, _)| integrate(samples, n, weight))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("integration thread"))
            .collect()
    });
    let mut error = Error::default();
    for (&(n, value), &expected) in picked.iter().zip(&reference) {
        // A cube texel covers a solid angle proportional to the cube of its largest component.
        let area = f64::from(n.abs().max_element().powi(3));
        let difference = value - expected;
        error += Error {
            texels: 1.0,
            square: f64::from(difference).powi(2),
            reference_square: f64::from(expected).powi(2),
            worst: difference.abs(),
            peak: expected,
            sum: area * f64::from(value),
            reference_sum: area * f64::from(expected),
        };
    }
    error
}

/// The error of specular levels `1..` and, last, of the irradiance cube.
fn errors(label: &str, baked: &Baked, samples: &[Sample]) -> Vec<Error> {
    let mut errors = Vec::new();
    for (mip, level) in baked.specular.iter().enumerate().skip(1) {
        let roughness = mip as f32 / (IBL_SPECULAR_MIPS - 1) as f32;
        errors.push(compare(level, samples, ggx_weight(roughness)));
    }
    errors.push(compare(&baked.irradiance, samples, |cos| cos));
    for (i, error) in errors.iter().enumerate() {
        eprintln!("{label} level {}: {}", i + 1, error.report());
    }
    errors
}

fn gpu() -> Option<GpuContext> {
    match GpuContext::headless() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

#[test]
fn small_bright_lamps_are_filtered_to_their_integrals() {
    let Some(gpu) = gpu() else { return };
    let mut pooled = [[Error::default(); IBL_SPECULAR_MIPS as usize]; 2];
    for (label, toward) in [
        ("low lamp", Vec3::new(0.8, 0.25, -0.5)),
        ("high lamp", Vec3::new(-0.2, 1.0, 0.35)),
        ("side lamp", Vec3::new(-0.3, -0.4, 0.9)),
        ("back lamp", Vec3::new(-0.7, 0.6, 0.1)),
    ] {
        let image = Equirect::new(256, 128, lamp(toward));
        let samples = quadrature(&image, 2);
        let equirect = errors(
            label,
            &bake_equirect(&gpu, &mut IblCache::new(&gpu.device), &image),
            &samples,
        );
        let (probe, samples) = bake_probe(&gpu, 128, lamp(toward));
        let probe = errors(&format!("{label} probe"), &probe, &samples);
        for (pooled, errors) in pooled.iter_mut().zip([equirect, probe]) {
            for (pooled, error) in pooled.iter_mut().zip(errors) {
                *pooled += error;
            }
        }
    }
    // Reading single texels where the samples land gave relative errors above 2 at every level
    // but the sharpest (0.37 for an environment, 1.06 for a probe).
    let limits = [
        [0.12, 0.3, 0.4, 0.7, 1.0, 0.25],
        [0.5, 0.6, 0.8, 1.3, 1.4, 0.55],
    ];
    for ((label, errors), limits) in ["environment", "probe"].iter().zip(pooled).zip(limits) {
        for (i, (error, limit)) in errors.iter().zip(limits).enumerate() {
            let line = format!("pooled {label} level {}: {}", i + 1, error.report());
            eprintln!("{line}");
            assert!(error.relative_rmse() < limit, "{line}, limit {limit}");
            assert!((error.energy() - 1.0).abs() < 0.05, "{line}");
        }
    }
}

#[test]
fn a_smooth_environment_matches_its_integral() {
    let Some(gpu) = gpu() else { return };
    let image = Equirect::new(256, 128, smooth);
    let samples = quadrature(&image, 2);
    let (probe, probe_samples) = bake_probe(&gpu, 128, smooth);
    for (label, baked, samples) in [
        (
            "smooth",
            bake_equirect(&gpu, &mut IblCache::new(&gpu.device), &image),
            samples,
        ),
        ("smooth probe", probe, probe_samples),
    ] {
        for error in errors(label, &baked, &samples) {
            assert!(error.psnr_db() > 36.0, "{label}: {}", error.report());
        }
    }
}

/// The mean of `(value, weight)` pairs.
fn mean(samples: impl Iterator<Item = (f32, f32)>) -> f64 {
    let (sum, total) = samples.fold((0.0, 0.0), |(sum, total), (value, weight)| {
        let w = f64::from(weight);
        (sum + w * f64::from(value), total + w)
    });
    sum / total
}

/// The mean radiance of `image` over the sphere, read with a bilinear filter.
fn mean_radiance(image: &Equirect) -> f64 {
    const SPLIT: u32 = 16;
    let mut weights = vec![0.0_f32; image.height as usize];
    for j in 0..image.height * SPLIT {
        let y = (j as f32 + 0.5) / SPLIT as f32;
        let area = (y / image.height as f32 * PI).sin();
        let row = (y - 0.5).max(0.0);
        let below = (row as usize + 1).min(weights.len() - 1);
        weights[row as usize] += area * (1.0 - row.fract());
        weights[below] += area * row.fract();
    }
    let rows = image.texels.chunks_exact(image.width as usize);
    mean(rows.zip(weights).map(|(row, w)| (row.iter().sum(), w))) / f64::from(image.width)
}

/// The light of each filtered level past the sharp one, irradiance last, relative to the mean radiance `expected`.
fn energies(baked: &Baked, expected: f64) -> Vec<f64> {
    let levels = baked.specular.iter().skip(1).chain([&baked.irradiance]);
    levels
        .map(|level| {
            let texels = level
                .iter()
                .map(|&(n, value)| (value, n.abs().max_element().powi(3)));
            mean(texels) / expected
        })
        .collect()
}

/// Filtering moves light about and must neither add nor lose any, wherever a lamp stands.
#[test]
fn every_lamp_keeps_its_light() {
    // The roughest lobe is wide, and the few samples it takes read limited solid angles, so a lamp
    // that is alone in the dark is only held to the right order there.
    const ROUGHEST: usize = IBL_SPECULAR_MIPS as usize - 2;
    let Some(gpu) = gpu() else { return };
    let off_pole = |degrees: f32, y: f32| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Vec3::new(0.6 * sin, y * cos, 0.8 * sin)
    };
    // The largest error in environment maps and in probes.
    let lamps = [
        ("zenith", Vec3::Y, 0.1, 0.1),
        ("nadir", Vec3::NEG_Y, 0.1, 0.1),
        ("1 degree off the zenith", off_pole(1.0, 1.0), 0.07, 0.1),
        ("2 degrees off the zenith", off_pole(2.0, 1.0), 0.06, 0.1),
        ("1 degree off the nadir", off_pole(1.0, -1.0), 0.07, 0.1),
        ("5 degrees off the nadir", off_pole(5.0, -1.0), 0.07, 0.09),
        ("cube corner", Vec3::ONE, 0.07, 0.11),
        ("opposite cube corner", Vec3::NEG_ONE, 0.11, 0.13),
        ("cube edge", Vec3::new(1.0, 0.0, 1.0), 0.1, 0.1),
        ("horizon", Vec3::new(1.0, 0.05, 0.1), 0.08, 0.08),
    ];
    let mut cache = IblCache::new(&gpu.device);
    let mut failures = Vec::new();
    let mut check = |line: String, energies: Vec<f64>, limit: f64| {
        eprintln!("{line}: {energies:.3?}");
        let off = |(i, e): (usize, &f64)| {
            let limit = if i == ROUGHEST { 0.6 } else { limit };
            (e - 1.0).abs() > limit
        };
        if energies.iter().enumerate().any(off) {
            failures.push(format!("{line}: {energies:.3?}, limit {limit}"));
        }
    };
    for (label, toward, map_limit, probe_limit) in lamps {
        // The sun is 0.27 degrees in radius.
        for (width, height, radius) in [
            (256, 128, 1.1),
            (1024, 512, 1.1),
            (1024, 512, 0.27),
            (2048, 1024, 0.27),
            (1000, 333, 1.1),
        ] {
            let image = Equirect::new(width, height, disc(toward, radius));
            let baked = bake_equirect(&gpu, &mut cache, &image);
            let line = format!("{width}x{height}, radius {radius}, {label}");
            check(line, energies(&baked, mean_radiance(&image)), map_limit);
        }
        for size in [128, 100, 255] {
            let (probe, samples) = bake_probe(&gpu, size, disc(toward, 3.0));
            let line = format!("{size} px probe, {label}");
            let expected = mean(samples.iter().map(|&(_, value, w)| (value, w)));
            check(line, energies(&probe, expected), probe_limit);
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A value that half floats hold.
const CONSTANT: f32 = 0.7001953;

fn values(baked: Baked) -> impl Iterator<Item = f32> {
    let levels = baked.specular.into_iter().chain([baked.irradiance]);
    levels.flatten().map(|(_, value)| value)
}

/// The largest distance of a texel from [`CONSTANT`] in probes that captured nothing else, in
/// steps of the half floats around it, by probe size.
fn constant_probe_errors(gpu: &GpuContext) -> Vec<(u32, f32)> {
    let off = |value: f32| (value - CONSTANT).abs() * 2048.0;
    [1, 2, 15, 100, 128, 255]
        .map(|size| {
            let (probe, _) = bake_probe(gpu, size, |_| CONSTANT);
            (size, values(probe).map(off).fold(0.0, f32::max))
        })
        .to_vec()
}

#[test]
fn a_constant_environment_stays_constant_and_a_broken_one_finite() {
    let Some(gpu) = gpu() else { return };
    let mut cache = IblCache::new(&gpu.device);
    for (width, height) in [
        (1, 1),
        (3, 1),
        (5, 3),
        (4096, 1),
        (1, 512),
        (1000, 333),
        (2048, 1024),
    ] {
        let mut image = Equirect::new(width, height, |_| CONSTANT);
        let baked = bake_equirect(&gpu, &mut cache, &image);
        assert!(values(baked).all(|v| v == CONSTANT), "{width}x{height}");

        image.texels[0] = f32::NAN;
        if let Some(last) = image.texels.last_mut() {
            *last = f32::INFINITY;
        }
        let baked = bake_equirect(&gpu, &mut cache, &image);
        assert!(values(baked).all(f32::is_finite), "{width}x{height}");
    }
    let errors = constant_probe_errors(&gpu);
    assert!(errors.iter().all(|&(_, steps)| steps <= 1.01), "{errors:?}");
}

/// Exact where the adapter samples a cube of one value exactly.
#[test]
fn a_constant_probe_stays_exactly_constant() {
    let Some(gpu) = gpu() else { return };
    let errors = constant_probe_errors(&gpu);
    assert!(errors.iter().all(|&(_, steps)| steps == 0.0), "{errors:?}");
}

/// An overflowed pixel counts as the brightest finite one, not as a whole coarse texel of them.
#[test]
fn an_infinite_captured_pixel_stays_as_small_as_a_pixel() {
    let Some(gpu) = gpu() else { return };
    let pixel = |value: f32| {
        // The direction of one texel centre of a 128-pixel face.
        let toward = Vec3::new(1.0, 20.5 / 64.0, -10.5 / 64.0).normalize();
        move |d: Vec3| if d.dot(toward) > 0.99999 { value } else { SKY }
    };
    let peak = |value: f32| {
        let (baked, _) = bake_probe(&gpu, 128, pixel(value));
        let rough = baked.specular.last().into_iter().flatten();
        rough.fold(0.0_f32, |peak, &(_, value)| peak.max(value))
    };
    let (finite, infinite) = (peak(65504.0), peak(f32::INFINITY));
    eprintln!("finite {finite}, infinite {infinite}");
    assert!(finite > SKY && infinite < finite * 6.0);
}
