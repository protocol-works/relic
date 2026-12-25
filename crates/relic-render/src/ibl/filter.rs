//! Filters a mipped cubemap into the two cubes of an [`super::IblEnvironment`] ([`CubeFilter`],
//! [`SourceCube`]). Loaded environment maps and reflection probes share it.
//!
//! The convolutions take few samples, so a sun or a lamp a degree across would fall between them
//! in most texels and be counted hundreds of times over in the rest. Each sample therefore reads
//! the level of the source whose texels cover the solid angle the sample stands for, up to a
//! limit that keeps broad gradients. The source is a cubemap because its texels are nearly square
//! and its filtering crosses face edges, neither of which holds for an equirectangular image near
//! its poles.

use super::convolve::draw_half_cube;
use super::{
    CUBE_FACES, CUBE_HALVES, HalfCube, IBL_FORMAT, IBL_SPECULAR_MIPS, create_half_cube_pipeline,
    cube_halves, sampled_cube_entry,
};
use crate::texture::BOX_SHARE_WGSL;

/// How a [`CubeFilter`] reads its [`SourceCube`].
#[derive(Clone, Copy, Debug)]
pub(super) struct FilterQuality {
    /// GGX samples per specular texel.
    pub specular_samples: u32,
    /// Cosine-weighted samples per irradiance texel.
    pub irradiance_samples: u32,
    /// Whether the source holds faces as `relic_core::CubeCamera` renders them, which are those
    /// of a cubemap mirrored in `z`.
    pub captured_faces: bool,
}

impl FilterQuality {
    fn wgsl(self) -> String {
        format!(
            "const SPECULAR_SAMPLES: u32 = {}u;\nconst IRRADIANCE_SAMPLES: u32 = {}u;\n\
             const SOURCE_Z: f32 = {};\n{CUBE_FILTER_WGSL}",
            self.specular_samples,
            self.irradiance_samples,
            if self.captured_faces { "-1.0" } else { "1.0" },
        )
    }
}

const CUBE_FILTER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
// The widest solid angle one sample is averaged over, in steradians (about 13 degrees across).
// Wider averages would flatten broad gradients, which the samples resolve by themselves.
const MAX_SAMPLE_SOLID_ANGLE: f32 = 0.05;

@group(1) @binding(0) var source_sampler: sampler;
@group(1) @binding(1) var source: texture_cube<f32>;

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn sample_source(dir: vec3<f32>, level: f32) -> vec3<f32> {
    let d = vec3<f32>(dir.xy, dir.z * SOURCE_Z);
    let rgb = textureSampleLevel(source, source_sampler, d, level).rgb;
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(65500.0));
}

// Radiance along unit `dir`, averaged over about `solid_angle` steradians.
fn sample_source_filtered(dir: vec3<f32>, solid_angle: f32) -> vec3<f32> {
    let size = f32(textureDimensions(source).x);
    let a = abs(dir);
    let major = max(a.x, max(a.y, a.z));
    let texel = 4.0 / (size * size) * major * major * major;
    let wanted = min(solid_angle, MAX_SAMPLE_SOLID_ANGLE);
    return sample_source(dir, max(0.5 * log2(wanted / texel), 0.0));
}

fn tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

// Averages the finer texels that texel `i` of a face covers by their solid angle. A captured pixel
// can hold an infinity, which must not grow with every level.
fn halve(face: u32, i: vec2<u32>) -> vec4<f32> {
    let s = textureDimensions(source).x;
    let d = max(s / 2u, 1u);
    let first = i * s / d;
    // Like the convolutions below, this sums differences to the first sample, which keeps a constant
    // environment exactly constant.
    var base = vec4<f32>(0.0);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var ky = 0u; ky < 3u; ky += 1u) {
        let wy = share(i.y, first.y + ky, s, d);
        for (var kx = 0u; kx < 3u; kx += 1u) {
            let area = wy * share(i.x, first.x + kx, s, d);
            if area <= 0.0 {
                continue;
            }
            let texel = vec2<f32>(first + vec2<u32>(kx, ky)) + 0.5;
            let dir = cube_face_dir(face, texel / f32(s));
            let a = abs(dir);
            let major = max(a.x, max(a.y, a.z));
            let w = area * major * major * major;
            let tap = textureSampleLevel(source, source_sampler, dir, 0.0);
            let c = clamp(tap, vec4<f32>(0.0), vec4<f32>(65500.0));
            if kx + ky == 0u {
                base = c;
            }
            sum += w * (c - base);
            total += w;
        }
    }
    return base + sum / total;
}

@fragment
fn fs_halve(in: FsOut) -> Faces {
    let first = u32(u.face_roughness.x + 0.5);
    let i = vec2<u32>(in.position.xy);
    return Faces(halve(first, i), halve(first + 1u, i), halve(first + 2u, i));
}

fn prefilter(n: vec3<f32>) -> vec4<f32> {
    let roughness = clamp(u.face_roughness.y, 0.0, 1.0);

    if roughness <= 0.005 {
        return vec4<f32>(sample_source(n, 0.0), 1.0);
    }

    let basis = tangent_basis(n);
    let a = roughness * roughness;
    let a2_minus_1 = a * a - 1.0;
    var base = vec3<f32>(0.0);
    var acc = vec3<f32>(0.0);
    var total_w = 0.0;

    for (var i: u32 = 0u; i < SPECULAR_SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SPECULAR_SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + a2_minus_1 * xi.y, 1e-6), 0.0));
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let h = normalize(basis * h_local);
        let l = normalize(2.0 * dot(n, h) * h - n);
        let ndotl = max(dot(n, l), 0.0);
        if ndotl > 0.0 {
            // The view is along the normal, so the density of `l` is `D(h) / 4`.
            let q = cos_theta * cos_theta * a2_minus_1 + 1.0;
            let solid_angle = 4.0 * PI * q * q / (f32(SPECULAR_SAMPLES) * a * a);
            let c = sample_source_filtered(l, solid_angle);
            // The first sample is the normal itself, so it always counts.
            if i == 0u {
                base = c;
            }
            acc += (c - base) * ndotl;
            total_w += ndotl;
        }
    }

    let out_rgb = select(sample_source(n, 0.0), base + acc / total_w, total_w > 1e-5);
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(65500.0)), 1.0);
}

@fragment
fn fs_prefilter(in: FsOut) -> Faces {
    let d = face_dirs(in.uv);
    return Faces(prefilter(d[0]), prefilter(d[1]), prefilter(d[2]));
}

fn irradiance(n: vec3<f32>) -> vec4<f32> {
    let basis = tangent_basis(n);

    // Cosine-weighted hemisphere Hammersley sampling (`pdf = cos_theta / PI` -> `E = mean(L)`).
    var base = vec3<f32>(0.0);
    var acc = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < IRRADIANCE_SAMPLES; i = i + 1u) {
        let xi = hammersley(i, IRRADIANCE_SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max(1.0 - xi.y, 0.0));
        let sin_theta = sqrt(max(xi.y, 0.0));
        let l_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let l = normalize(basis * l_local);
        let solid_angle = PI / (f32(IRRADIANCE_SAMPLES) * max(cos_theta, 0.01));
        let c = sample_source_filtered(l, solid_angle);
        if i == 0u {
            base = c;
        }
        acc += c - base;
    }

    let mean = base + acc / f32(IRRADIANCE_SAMPLES);
    return vec4<f32>(clamp(mean, vec3<f32>(0.0), vec3<f32>(65500.0)), 1.0);
}

@fragment
fn fs_irradiance(in: FsOut) -> Faces {
    let d = face_dirs(in.uv);
    return Faces(irradiance(d[0]), irradiance(d[1]), irradiance(d[2]));
}
"#;

/// The pipelines that build the mips of a [`SourceCube`] and convolve it.
#[derive(Debug)]
pub(super) struct CubeFilter {
    source_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    source_format: wgpu::TextureFormat,
    halve_pipeline: wgpu::RenderPipeline,
    prefilter_pipeline: wgpu::RenderPipeline,
    irradiance_pipeline: wgpu::RenderPipeline,
}

impl CubeFilter {
    /// Compiles the filter for sources stored in `source_format`, whose passes take their face
    /// and roughness from a bind group of `slot_bgl`.
    pub(super) fn new(
        device: &wgpu::Device,
        slot_bgl: &wgpu::BindGroupLayout,
        source_format: wgpu::TextureFormat,
        quality: FilterQuality,
    ) -> Self {
        let src = format!(
            "{}\n{BOX_SHARE_WGSL}\n{}",
            super::shaders::CUBE_FACE_WGSL,
            quality.wgsl()
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-ibl-cube-filter-shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let source_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-ibl-source-cube-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                sampled_cube_entry(1),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-ibl-cube-filter-pl"),
            bind_group_layouts: &[Some(slot_bgl), Some(&source_bgl)],
            immediate_size: 0,
        });
        let pipeline = |label: &str, entry: &str, format: wgpu::TextureFormat| {
            create_half_cube_pipeline(device, label, &layout, &shader, entry, format)
        };
        Self {
            halve_pipeline: pipeline("relic-ibl-halve-pipeline", "fs_halve", source_format),
            prefilter_pipeline: pipeline(
                "relic-ibl-prefilter-pipeline",
                "fs_prefilter",
                IBL_FORMAT,
            ),
            irradiance_pipeline: pipeline(
                "relic-ibl-irradiance-pipeline",
                "fs_irradiance",
                IBL_FORMAT,
            ),
            sampler: super::create_trilinear_clamp_sampler(device, "relic-ibl-source-sampler"),
            source_bgl,
            source_format,
        }
    }

    /// The format of the sources this filter was compiled for.
    pub(super) fn source_format(&self) -> wgpu::TextureFormat {
        self.source_format
    }

    /// Fills the mips of `source` from its base level, then filters it: the specular levels
    /// `first_mip..` into `prefiltered` (two halves to a level) and the irradiance into
    /// `irradiance`. `slot_bgs` holds the uniforms of every specular level and, last, those of
    /// the irradiance.
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot_bgs: &[wgpu::BindGroup],
        source: &SourceCube,
        first_mip: u32,
        prefiltered: &[HalfCube],
        irradiance: &[HalfCube],
    ) {
        for (finer, halves) in &source.mips {
            for (slot, dst) in slot_bgs.iter().zip(halves) {
                let pipeline = &self.halve_pipeline;
                draw_half_cube(encoder, "relic-ibl-halve-pass", pipeline, slot, finer, dst);
            }
        }
        let slots = &slot_bgs[(first_mip * CUBE_HALVES) as usize..];
        for (slot, dst) in slots.iter().zip(prefiltered) {
            let (pipeline, source) = (&self.prefilter_pipeline, &source.bind_group);
            draw_half_cube(
                encoder,
                "relic-ibl-prefilter-pass",
                pipeline,
                slot,
                source,
                dst,
            );
        }
        let slots = &slot_bgs[(IBL_SPECULAR_MIPS * CUBE_HALVES) as usize..];
        for (slot, dst) in slots.iter().zip(irradiance) {
            let (pipeline, source) = (&self.irradiance_pipeline, &source.bind_group);
            draw_half_cube(
                encoder,
                "relic-ibl-irradiance-pass",
                pipeline,
                slot,
                source,
                dst,
            );
        }
    }
}

/// The radiance a [`CubeFilter`] convolves: a cubemap whose base level the caller writes.
#[derive(Debug)]
pub(super) struct SourceCube {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    base: [HalfCube; CUBE_HALVES as usize],
    /// For each level past the first, the finer level it is halved from and its faces.
    mips: Vec<(wgpu::BindGroup, [HalfCube; CUBE_HALVES as usize])>,
}

impl SourceCube {
    /// Allocates a cubemap with faces `size` texels wide in the source format of `filter`.
    pub(super) fn new(device: &wgpu::Device, filter: &CubeFilter, size: u32) -> Self {
        let size = size.max(1);
        // No sample is wider than a texel of an 8-wide level.
        let mip_level_count =
            1 + (0..size.ilog2()).take_while(|&mip| size >> mip > 8).count() as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-ibl-source-cube"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: CUBE_FACES,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: filter.source_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let bind = |base_mip_level, levels| {
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("relic-ibl-source-cube-view"),
                dimension: Some(wgpu::TextureViewDimension::Cube),
                base_mip_level,
                mip_level_count: Some(levels),
                ..Default::default()
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relic-ibl-source-cube-bg"),
                layout: &filter.source_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Sampler(&filter.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            })
        };
        let label = "relic-ibl-source-face";
        let mips = (1..mip_level_count)
            .map(|mip| (bind(mip - 1, 1), cube_halves(&texture, label, mip)))
            .collect();
        Self {
            bind_group: bind(0, mip_level_count),
            base: cube_halves(&texture, label, 0),
            mips,
            texture,
        }
    }

    /// The base level as render targets.
    pub(super) fn base(&self) -> &[HalfCube; CUBE_HALVES as usize] {
        &self.base
    }

    /// The cubemap, for writing its base level.
    pub(super) fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
}
