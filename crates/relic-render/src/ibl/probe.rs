//! Reflection probes ([`CubeProbe`]): six rendered faces filtered into an [`IblEnvironment`]
//! entirely on the GPU.
//!
//! The faces are copied into a six-layer texture, unwrapped into an equirectangular image, and
//! that image goes through the same GGX and irradiance convolutions as a loaded environment
//! map. Nothing is read back.

use super::convolve::begin_color_pass;
use super::{CUBE_FACES, IBL_FORMAT, IblCache, IblEnvironment, create_fullscreen_ibl_pipeline};
/// Widest equirectangular image a probe is unwrapped into.
const MAX_EQUIRECT_WIDTH: u32 = 2048;

/// Unwraps six faces rendered by `relic_core::CubeCamera::face_camera` into the equirectangular
/// layout the IBL convolutions sample. The face table matches `relic_core::CUBE_CAMERA_FACES`.
const FACES_TO_EQUIRECT_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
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

@group(0) @binding(0) var face_sampler: sampler;
@group(0) @binding(1) var faces: texture_2d_array<f32>;

@fragment
fn fs_equirect(in: FsOut) -> @location(0) vec4<f32> {
    let phi = (in.uv.x - 0.5) * TAU;
    let theta = in.uv.y * PI;
    let d = vec3<f32>(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
    let a = abs(d);

    var face = 0;
    var forward = vec3<f32>(1.0, 0.0, 0.0);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if a.x >= a.y && a.x >= a.z {
        if d.x < 0.0 {
            face = 1;
            forward = vec3<f32>(-1.0, 0.0, 0.0);
        }
    } else if a.y >= a.z {
        if d.y >= 0.0 {
            face = 2;
            forward = vec3<f32>(0.0, 1.0, 0.0);
            up = vec3<f32>(0.0, 0.0, 1.0);
        } else {
            face = 3;
            forward = vec3<f32>(0.0, -1.0, 0.0);
            up = vec3<f32>(0.0, 0.0, -1.0);
        }
    } else if d.z >= 0.0 {
        face = 4;
        forward = vec3<f32>(0.0, 0.0, 1.0);
    } else {
        face = 5;
        forward = vec3<f32>(0.0, 0.0, -1.0);
    }

    let right = cross(forward, up);
    let along = max(dot(d, forward), 1e-6);
    let uv = vec2<f32>(0.5 + 0.5 * dot(d, right) / along, 0.5 - 0.5 * dot(d, up) / along);
    let rgb = textureSampleLevel(faces, face_sampler, uv, face, 0.0).rgb;
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(65500.0)), 1.0);
}
"#;

/// The pipeline that unwraps probe faces, shared by every [`CubeProbe`] of a renderer.
#[derive(Debug)]
pub(crate) struct ProbeBaker {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl ProbeBaker {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-probe-equirect-shader"),
            source: wgpu::ShaderSource::Wgsl(FACES_TO_EQUIRECT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-probe-equirect-bgl"),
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
            label: Some("relic-probe-equirect-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = create_fullscreen_ibl_pipeline(
            device,
            "relic-probe-equirect-pipeline",
            &layout,
            &shader,
            "fs_equirect",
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
            pipeline,
            sampler,
        }
    }
}

/// GPU storage of one reflection probe: the six captured faces, their equirectangular unwrap,
/// and the [`IblEnvironment`] filtered from it. Re-baking reuses every texture.
#[derive(Debug)]
pub(crate) struct CubeProbe {
    resolution: u32,
    format: wgpu::TextureFormat,
    faces: wgpu::Texture,
    faces_bg: wgpu::BindGroup,
    equirect_view: wgpu::TextureView,
    equirect_bg: wgpu::BindGroup,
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

        let width = (resolution * 4).min(MAX_EQUIRECT_WIDTH);
        let equirect = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-probe-equirect"),
            size: wgpu::Extent3d {
                width,
                height: (width / 2).max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let equirect_view = equirect.create_view(&Default::default());
        let equirect_bg = cache.equirect_bind_group(device, &equirect_view);

        Self {
            resolution,
            format,
            faces,
            faces_bg,
            equirect_view,
            equirect_bg,
            env: cache.new_environment(device),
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

    /// Unwraps the six faces and filters them into [`Self::env`].
    pub(crate) fn encode_bake(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cache: &IblCache,
        baker: &ProbeBaker,
    ) {
        {
            let mut pass =
                begin_color_pass(encoder, "relic-probe-equirect-pass", &self.equirect_view);
            pass.set_pipeline(&baker.pipeline);
            pass.set_bind_group(0, &self.faces_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        cache.encode_convolution(encoder, &self.equirect_bg, &self.env);
    }
}
