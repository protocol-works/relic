//! Reflection probes ([`CubeProbe`]): six rendered faces filtered into an [`IblEnvironment`]
//! entirely on the GPU.
//!
//! The faces are copied into a six-layer texture and convolved directly into the GGX prefiltered
//! specular cubemap and cosine-weighted irradiance cubemap — avoiding an intermediate
//! equirectangular unwrap pass and per-sample `atan2`/`acos` trigonometry. Nothing is read back.

use super::convolve::begin_color_pass;
use super::{
    CUBE_FACES, IBL_FORMAT, IBL_SPECULAR_MIPS, IblCache, IblEnvironment, create_cube_face_mip_view,
    create_fullscreen_ibl_pipeline,
};

/// Direct cubemap-array GGX prefilter and cosine-irradiance convolution matching
/// `relic_core::CUBE_CAMERA_FACES` (no equirectangular unwrap or `atan2`/`acos` per sample).
const PROBE_CONVOLVE_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

struct FsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: FsOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct BakeUniforms {
    face_roughness: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BakeUniforms;
@group(1) @binding(0) var face_sampler: sampler;
@group(1) @binding(1) var faces: texture_2d_array<f32>;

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

// WebGPU cubemap face direction matching `TextureViewDimension::Cube`:
// +X (0), -X (1), +Y (2), -Y (3), +Z (4), -Z (5).
fn cube_face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let s = uv.x * 2.0 - 1.0;
    let t = 1.0 - uv.y * 2.0;
    var d = vec3<f32>(0.0, 0.0, 1.0);
    switch face {
        case 0u: { d = vec3<f32>( 1.0,  t, -s); }
        case 1u: { d = vec3<f32>(-1.0,  t,  s); }
        case 2u: { d = vec3<f32>( s,  1.0, -t); }
        case 3u: { d = vec3<f32>( s, -1.0,  t); }
        case 4u: { d = vec3<f32>( s,  t,  1.0); }
        default: { d = vec3<f32>(-s,  t, -1.0); }
    }
    return normalize(d);
}

// Samples the 6 captured `CubeCamera` faces directly along `d` (matching `CUBE_CAMERA_FACES`).
fn sample_faces(d: vec3<f32>) -> vec3<f32> {
    let a = abs(d);
    var face = 0;
    var uv = vec2<f32>(0.5);
    if a.x >= a.y && a.x >= a.z {
        let inv = 0.5 / max(a.x, 1e-6);
        if d.x >= 0.0 {
            face = 0;
            uv = vec2<f32>(0.5 + d.z * inv, 0.5 - d.y * inv);
        } else {
            face = 1;
            uv = vec2<f32>(0.5 - d.z * inv, 0.5 - d.y * inv);
        }
    } else if a.y >= a.z {
        let inv = 0.5 / max(a.y, 1e-6);
        if d.y >= 0.0 {
            face = 2;
            uv = vec2<f32>(0.5 + d.x * inv, 0.5 - d.z * inv);
        } else {
            face = 3;
            uv = vec2<f32>(0.5 + d.x * inv, 0.5 + d.z * inv);
        }
    } else {
        let inv = 0.5 / max(a.z, 1e-6);
        if d.z >= 0.0 {
            face = 4;
            uv = vec2<f32>(0.5 - d.x * inv, 0.5 - d.y * inv);
        } else {
            face = 5;
            uv = vec2<f32>(0.5 + d.x * inv, 0.5 - d.y * inv);
        }
    }
    let rgb = textureSampleLevel(faces, face_sampler, uv, face, 0.0).rgb;
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(65500.0));
}

fn tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

@fragment
fn fs_prefilter(in: FsOut) -> @location(0) vec4<f32> {
    let face = u32(u.face_roughness.x + 0.5);
    let roughness = clamp(u.face_roughness.y, 0.0, 1.0);
    let n = cube_face_dir(face, in.uv);

    if roughness <= 0.005 {
        return vec4<f32>(sample_faces(n), 1.0);
    }

    let basis = tangent_basis(n);
    let a = roughness * roughness;
    let a2_minus_1 = a * a - 1.0;
    var acc = vec3<f32>(0.0);
    var total_w = 0.0;

    const SAMPLES: u32 = 32u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + a2_minus_1 * xi.y, 1e-6), 0.0));
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let h = normalize(basis * h_local);
        let l = normalize(2.0 * dot(n, h) * h - n);
        let ndotl = max(dot(n, l), 0.0);
        if ndotl > 0.0 {
            acc += sample_faces(l) * ndotl;
            total_w += ndotl;
        }
    }

    let out_rgb = select(sample_faces(n), acc / total_w, total_w > 1e-5);
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(65500.0)), 1.0);
}

@fragment
fn fs_irradiance(in: FsOut) -> @location(0) vec4<f32> {
    let face = u32(u.face_roughness.x + 0.5);
    let n = cube_face_dir(face, in.uv);
    let basis = tangent_basis(n);

    var acc = vec3<f32>(0.0);
    const SAMPLES: u32 = 64u;
    for (var i: u32 = 0u; i < SAMPLES; i = i + 1u) {
        let xi = hammersley(i, SAMPLES);
        let phi = TAU * xi.x;
        let cos_theta = sqrt(max(1.0 - xi.y, 0.0));
        let sin_theta = sqrt(max(xi.y, 0.0));
        let l_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        let l = normalize(basis * l_local);
        acc += sample_faces(l);
    }

    let irradiance = clamp(acc * (1.0 / f32(SAMPLES)), vec3<f32>(0.0), vec3<f32>(65500.0));
    return vec4<f32>(irradiance, 1.0);
}
"#;

/// The direct-from-faces convolution pipelines shared by every [`CubeProbe`] of a renderer.
#[derive(Debug)]
pub(crate) struct ProbeBaker {
    bgl: wgpu::BindGroupLayout,
    prefilter_pipeline: wgpu::RenderPipeline,
    irradiance_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl ProbeBaker {
    pub(crate) fn new(device: &wgpu::Device, cache: &IblCache) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-probe-convolve-shader"),
            source: wgpu::ShaderSource::Wgsl(PROBE_CONVOLVE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-probe-faces-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-probe-convolve-pl"),
            bind_group_layouts: &[Some(&cache.slot_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let prefilter_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-probe-prefilter-pipeline",
            &layout,
            &shader,
            "fs_prefilter",
            IBL_FORMAT,
        );
        let irradiance_pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-probe-irradiance-pipeline",
            &layout,
            &shader,
            "fs_irradiance",
            IBL_FORMAT,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-probe-face-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bgl,
            prefilter_pipeline,
            irradiance_pipeline,
            sampler,
        }
    }
}

/// GPU storage of one reflection probe: the six captured faces, cached convolution render-target
/// views, and the [`IblEnvironment`] filtered from them. Re-baking reuses every texture and view.
#[derive(Debug)]
pub(crate) struct CubeProbe {
    resolution: u32,
    format: wgpu::TextureFormat,
    faces: wgpu::Texture,
    faces_bg: wgpu::BindGroup,
    prefilter_views: Vec<wgpu::TextureView>,
    irradiance_views: [wgpu::TextureView; CUBE_FACES as usize],
    env: IblEnvironment,
}

impl CubeProbe {
    /// Allocates a probe whose faces are `resolution` pixels square in `format`, the color
    /// format of the targets the faces are rendered into.
    pub(crate) fn new(
        device: &wgpu::Device,
        cache: &IblCache,
        baker: &ProbeBaker,
        resolution: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let resolution = resolution.max(1);
        let faces = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-probe-faces"),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: CUBE_FACES,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let faces_view = faces.create_view(&wgpu::TextureViewDescriptor {
            label: Some("relic-probe-faces-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let faces_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-probe-faces-bg"),
            layout: &baker.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&baker.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&faces_view),
                },
            ],
        });

        let env = cache.new_environment(device);
        let mut prefilter_views = Vec::with_capacity((IBL_SPECULAR_MIPS * CUBE_FACES) as usize);
        for mip in 0..IBL_SPECULAR_MIPS {
            for face in 0..CUBE_FACES {
                prefilter_views.push(create_cube_face_mip_view(
                    &env._prefiltered_tex,
                    "relic-probe-prefilter-face-mip",
                    face,
                    mip,
                ));
            }
        }
        let irradiance_views = std::array::from_fn(|face| {
            create_cube_face_mip_view(
                &env._irradiance_tex,
                "relic-probe-irradiance-face",
                face as u32,
                0,
            )
        });

        Self {
            resolution,
            format,
            faces,
            faces_bg,
            prefilter_views,
            irradiance_views,
            env,
        }
    }

    /// Whether this probe was allocated for `resolution`-pixel faces in `format`.
    pub(crate) fn matches(&self, resolution: u32, format: wgpu::TextureFormat) -> bool {
        self.resolution == resolution.max(1) && self.format == format
    }

    /// The environment filtered by the last [`Self::encode_bake`].
    pub(crate) fn env(&self) -> &IblEnvironment {
        &self.env
    }

    /// Copies a rendered face (a single-sample `resolution`-square texture in the probe's
    /// format) into layer `face`.
    pub(crate) fn encode_face_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        rendered: &wgpu::Texture,
        face: u32,
    ) {
        encoder.copy_texture_to_texture(
            rendered.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: &self.faces,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: face.min(CUBE_FACES - 1),
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.resolution,
                height: self.resolution,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Filters the six captured faces directly into [`Self::env`].
    pub(crate) fn encode_bake(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cache: &IblCache,
        baker: &ProbeBaker,
    ) {
        for (slot, dst) in self.prefilter_views.iter().enumerate() {
            let mut pass = begin_color_pass(encoder, "relic-probe-prefilter-pass", dst);
            pass.set_pipeline(&baker.prefilter_pipeline);
            pass.set_bind_group(0, &cache.slot_bgs[slot], &[]);
            pass.set_bind_group(1, &self.faces_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        let irradiance_slot = (IBL_SPECULAR_MIPS * CUBE_FACES) as usize;
        for (face, dst) in self.irradiance_views.iter().enumerate() {
            let mut pass = begin_color_pass(encoder, "relic-probe-irradiance-pass", dst);
            pass.set_pipeline(&baker.irradiance_pipeline);
            pass.set_bind_group(0, &cache.slot_bgs[irradiance_slot + face], &[]);
            pass.set_bind_group(1, &self.faces_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
