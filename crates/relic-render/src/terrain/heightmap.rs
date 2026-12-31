//! Static clipmap ring geometry and 16-bit height + `Rg16Float` slope texture upload helpers for
//! [`super::TerrainPass`].

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use relic_core::HeightField;
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::TargetFormats;
use crate::ibl::f32_to_f16_clamped;

/// Static 2D integer grid vertex shared by all clipmap rings and L-trim strips (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct TerrainVertex {
    pub(super) grid_xz: [f32; 2],
}

impl TerrainVertex {
    pub(super) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x2,
        }],
    };
}

/// Per-ring instanced transform and CDLOD morphing parameters (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(super) struct TerrainRingInstance {
    /// `xy` = world XZ snap origin (multiple of `2 * cell_size`), `z` = `cell_size`, `w` = `morph_end`.
    pub(super) origin_scale: [f32; 4],
    /// `x` = `morph_start`, `y` = `1.0 / (morph_end - morph_start)`, `z` = `1.0` for outermost ring, `w` = `0.0`.
    pub(super) morph_params: [f32; 4],
}

impl TerrainRingInstance {
    pub(super) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
        ],
    };
}

/// Static GPU buffers holding the reusable clipmap ring grid and all 4 L-trim variants.
#[derive(Debug)]
pub(super) struct TerrainMesh {
    pub(super) grid_resolution: u32,
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) center_indices: Range<u32>,
    pub(super) hollow_indices: Range<u32>,
    pub(super) trim_indices: [Range<u32>; 4],
}

/// Cached GPU heightmap: heights packed into `Rg8Unorm` and slopes in `Rg16Float`.
#[derive(Debug)]
pub(super) struct TerrainHeightGpu {
    pub(super) content_id: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) height_view: wgpu::TextureView,
    pub(super) slope_view: wgpu::TextureView,
}

/// Builds the static vertex & index buffers for a clipmap grid of resolution `n` (multiple of 4).
pub(super) fn build_clipmap_mesh(device: &wgpu::Device, n: u32) -> TerrainMesh {
    let half = (n / 2) as i32;
    let quarter = (n / 4) as i32;
    let stride = n + 1;

    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    for iz in -half..=half {
        for ix in -half..=half {
            vertices.push(TerrainVertex {
                grid_xz: [ix as f32, iz as f32],
            });
        }
    }

    let idx = |ix: i32, iz: i32| -> u32 { ((iz + half) as u32) * stride + ((ix + half) as u32) };
    let push_quad = |indices: &mut Vec<u32>, ix: i32, iz: i32| {
        let a = idx(ix, iz);
        let b = idx(ix + 1, iz);
        let c = idx(ix, iz + 1);
        let d = idx(ix + 1, iz + 1);
        // Right-handed +Y up CCW winding: (a, c, b) and (b, c, d).
        indices.extend_from_slice(&[a, c, b, b, c, d]);
    };

    let mut indices = Vec::with_capacity((n * n * 12) as usize);

    // 1. Center solid grid (Ring 0): full [-half, half) x [-half, half).
    let center_start = indices.len() as u32;
    for iz in -half..half {
        for ix in -half..half {
            push_quad(&mut indices, ix, iz);
        }
    }
    let center_indices = center_start..indices.len() as u32;

    // 2. Hollow ring (Rings 1..): omits [-quarter, quarter + 1) x [-quarter, quarter + 1).
    let hollow_start = indices.len() as u32;
    for iz in -half..half {
        for ix in -half..half {
            let in_hole = ix >= -quarter && ix < quarter + 1 && iz >= -quarter && iz < quarter + 1;
            if !in_hole {
                push_quad(&mut indices, ix, iz);
            }
        }
    }
    let hollow_indices = hollow_start..indices.len() as u32;

    // 3. Four static L-trim variants for (ox, oz) in {0, 1} x {0, 1}.
    let mut trim_indices = [0..0, 0..0, 0..0, 0..0];
    for oz in 0..=1_i32 {
        for ox in 0..=1_i32 {
            let start = indices.len() as u32;
            for iz in -quarter..(quarter + 1) {
                for ix in -quarter..(quarter + 1) {
                    let covered_by_inner = ix >= -quarter + ox
                        && ix < quarter + ox
                        && iz >= -quarter + oz
                        && iz < quarter + oz;
                    if !covered_by_inner {
                        push_quad(&mut indices, ix, iz);
                    }
                }
            }
            trim_indices[(ox + oz * 2) as usize] = start..indices.len() as u32;
        }
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-terrain-clipmap-verts"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-terrain-clipmap-indices"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    TerrainMesh {
        grid_resolution: n,
        vertex_buffer,
        index_buffer,
        center_indices,
        hollow_indices,
        trim_indices,
    }
}

/// Slope between the neighbours of sample `i` along an axis of `len` samples: `height` per
/// `1 / side` of the terrain's width. One-sided at the borders.
fn axis_slope(i: usize, len: usize, side: f32, height: impl Fn(usize) -> f32) -> f32 {
    let (before, after) = (i.saturating_sub(1), (i + 1).min(len - 1));
    let span = after.saturating_sub(before).max(1) as f32;
    (height(after) - height(before)) / span * ((len - 1) as f32 / side)
}

/// Uploads normalized `[0.0, 1.0]` heights as 16 bits in two `Rg8Unorm` channels, and their
/// slopes along X and Z as `Rg16Float`, which the sampler can filter without steps.
pub(super) fn upload_heightmap(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    hf: &HeightField,
) -> TerrainHeightGpu {
    let w = hf.width() as usize;
    let h = hf.height() as usize;
    let samples = hf.samples();
    let side = w.max(h).max(2) as f32;
    let mut heights: Vec<u8> = Vec::with_capacity(w * h * 2);
    let mut slopes: Vec<u16> = Vec::with_capacity(w * h * 2);
    for z in 0..h {
        for x in 0..w {
            let packed = (samples[z * w + x].clamp(0.0, 1.0) * 65535.0).round() as u16;
            heights.extend_from_slice(&packed.to_be_bytes());
            let along_x = axis_slope(x, w, side, |x| samples[z * w + x]);
            let along_z = axis_slope(z, h, side, |z| samples[z * w + x]);
            slopes.extend([along_x, along_z].map(f32_to_f16_clamped));
        }
    }
    let upload = |label, format, bytes_per_texel: u32, data: &[u8]| {
        let size = wgpu::Extent3d {
            width: hf.width(),
            height: hf.height(),
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(hf.width().saturating_mul(bytes_per_texel)),
                rows_per_image: Some(hf.height()),
            },
            size,
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    };
    TerrainHeightGpu {
        content_id: hf.content_id(),
        width: hf.width(),
        height: hf.height(),
        height_view: upload(
            "relic-terrain-heightmap",
            wgpu::TextureFormat::Rg8Unorm,
            2,
            &heights,
        ),
        slope_view: upload(
            "relic-terrain-slopes",
            wgpu::TextureFormat::Rg16Float,
            4,
            bytemuck::cast_slice(&slopes),
        ),
    }
}

pub(super) fn base_bgl_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
    [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(
                    std::mem::size_of::<super::TerrainUniforms>() as u64,
                ),
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
    ]
}

pub(super) fn create_pipeline(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
    source: &str,
) -> wgpu::RenderPipeline {
    let shader = crate::shader_module::create(
        device,
        "relic-terrain-clipmap-shader",
        source,
        hook.map(|hook| hook.shader(0)),
        None,
    );
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-terrain-clipmap-layout"),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("relic-terrain-clipmap-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(TerrainVertex::LAYOUT),
                Some(TerrainRingInstance::LAYOUT),
            ],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: formats.color,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: formats.depth,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: formats.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}
