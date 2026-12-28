//! Physical `Depth32Float` tile pool (`128 × 128` pages) and single-pass dynamic-offset shadow
//! rasterizer for dirty virtual clipmap pages.

use std::num::NonZeroU64;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use relic_core::{MAX_VSM_PHYSICAL_POOL_PAGES, VSM_PAGE_TEXELS};

use super::page_table::DirtyPageJob;
use crate::context::DEPTH_FORMAT;
use crate::mesh::{GpuVertex, InstanceData};
use crate::renderer::{BatchArena, BatchId, MatTexId, MaterialBindCache};
use crate::texture::DefaultTextures;
use crate::upload::BufferUploader;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PageShadowUniforms {
    view_proj: [[f32; 4]; 4],
}

/// One hardware-instanced shadow batch draw range inside a dirty `128 × 128` virtual page.
#[derive(Clone, Debug)]
pub(crate) struct VsmBatchDraw {
    pub(crate) batch_id: BatchId,
    pub(crate) range: Range<u32>,
    pub(crate) cutout: Option<(MatTexId, bool)>,
}

/// Prepared draw list for one dirty virtual page (`job_index` into `page_uniform_buf`).
#[derive(Clone, Debug, Default)]
pub(crate) struct PreparedDirtyPage {
    pub(crate) phys_col: u32,
    pub(crate) phys_row: u32,
    pub(crate) draws: Vec<VsmBatchDraw>,
}

const VSM_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
const VSM_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

const VSM_CUTOUT_VERTEX_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: std::mem::offset_of!(GpuVertex, pos) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float16x2,
        offset: std::mem::offset_of!(GpuVertex, uv_f16) as u64,
        shader_location: 2,
    },
];

const VSM_CUTOUT_INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 0,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 32,
        shader_location: 5,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 64,
        shader_location: 7,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 80,
        shader_location: 8,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 96,
        shader_location: 9,
    },
];

const VSM_DEPTH_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> light: LightUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertIn) -> @builtin(position) vec4<f32> {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    return light.view_proj * vec4<f32>(world_pos, 1.0);
}
"#;

const VSM_CUTOUT_WGSL: &str = r#"
struct LightUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> light: LightUniforms;
@group(1) @binding(0) var mat_sampler: sampler;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;

struct CutoutVertIn {
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
    @location(7) inst_material: vec4<f32>,
    @location(8) inst_uv_transform: vec4<f32>,
    @location(9) inst_shadow_flags: vec4<f32>,
};

struct CutoutVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) cutout_params: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unpack_alpha_cutoff(packed: f32) -> vec2<f32> {
    if packed >= 0.0 {
        return vec2<f32>(packed, 0.0);
    }
    let raw = -packed;
    let q = floor((raw - 1e-5) * 0.5);
    return vec2<f32>(clamp(raw - q * 2.0, 0.0, 1.0), q * (1.0 / 512.0));
}

@vertex
fn vs_cutout(v: CutoutVertIn) -> CutoutVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    let cp = unpack_alpha_cutoff(v.inst_shadow_flags.z);
    var out: CutoutVertOut;
    out.clip_pos = light.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = v.uv * v.inst_uv_transform.xy + v.inst_uv_transform.zw;
    out.cutout_params = vec3<f32>(clamp(v.inst_material.z, 0.0, 1.0), cp.x, cp.y);
    return out;
}

@fragment
fn fs_cutout(in: CutoutVertOut) {
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let sample_a = textureSample(albedo_tex, mat_sampler, in.uv).a;
    if in.cutout_params.y > 0.0 {
        var kept = sample_a * in.cutout_params.x;
        if in.cutout_params.z > 0.0 {
            let size = vec2<f32>(textureDimensions(albedo_tex, 0));
            let texels = max(dot(duv1 * size, duv1 * size), dot(duv2 * size, duv2 * size));
            let mip = max(0.5 * log2(max(texels, 1e-8)), 0.0);
            kept *= 1.0 + in.cutout_params.z * mip;
        }
        if kept < in.cutout_params.y {
            discard;
        }
    }
}
"#;

const VSM_CLEAR_WGSL: &str = r#"
@vertex
fn vs_clear(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;
    return vec4<f32>(x, y, 1.0, 1.0);
}
"#;

/// Physical `Depth32Float` tile atlas and dynamic-offset rasterizer owned by
/// [`super::VirtualShadowPass`].
#[derive(Debug)]
pub(crate) struct VsmPoolRasterizer {
    pipeline: wgpu::RenderPipeline,
    cutout_pipelines: [wgpu::RenderPipeline; 2],
    clear_pipeline: wgpu::RenderPipeline,
    page_uniform_buf: wgpu::Buffer,
    page_uniform_bg: wgpu::BindGroup,
    uniform_stride: u32,
    upload_scratch: Vec<u8>,
    pool_texture: Option<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
    pool_generation: u64,
    _dummy_texture: wgpu::Texture,
    dummy_view: wgpu::TextureView,
}

impl VsmPoolRasterizer {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(64);
        let uniform_stride =
            (std::mem::size_of::<PageShadowUniforms>() as u32).div_ceil(align) * align;
        let buf_size = u64::from(uniform_stride) * u64::from(MAX_VSM_PHYSICAL_POOL_PAGES);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-vsm-page-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<PageShadowUniforms>() as u64
                    ),
                },
                count: None,
            }],
        });
        let mat_bgl = DefaultTextures::create_bind_group_layout(device);

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vsm-depth-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let cutout_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vsm-cutout-pl"),
            bind_group_layouts: &[Some(&bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vsm-depth-shader"),
            source: wgpu::ShaderSource::Wgsl(VSM_DEPTH_WGSL.into()),
        });
        let cutout_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vsm-cutout-shader"),
            source: wgpu::ShaderSource::Wgsl(VSM_CUTOUT_WGSL.into()),
        });
        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-vsm-clear-shader"),
            source: wgpu::ShaderSource::Wgsl(VSM_CLEAR_WGSL.into()),
        });

        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VSM_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &VSM_INSTANCE_ATTRS,
            }),
        ];
        let cutout_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VSM_CUTOUT_VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<InstanceData>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &VSM_CUTOUT_INSTANCE_ATTRS,
            }),
        ];

        let depth_stencil = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.75,
                clamp: 0.0,
            },
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-vsm-depth-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cutout_pipelines = std::array::from_fn(|ds_idx| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relic-vsm-cutout-pipeline"),
                layout: Some(&cutout_layout),
                vertex: wgpu::VertexState {
                    module: &cutout_shader,
                    entry_point: Some("vs_cutout"),
                    compilation_options: Default::default(),
                    buffers: &cutout_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &cutout_shader,
                    entry_point: Some("fs_cutout"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: if ds_idx == 1 {
                        None
                    } else {
                        Some(wgpu::Face::Back)
                    },
                    ..Default::default()
                },
                depth_stencil: depth_stencil.clone(),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        });

        let clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-vsm-clear-pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let clear_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-vsm-clear-pipeline"),
            layout: Some(&clear_layout),
            vertex: wgpu::VertexState {
                module: &clear_shader,
                entry_point: Some("vs_clear"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let page_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-vsm-page-uniforms"),
            size: buf_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let page_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-vsm-page-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &page_uniform_buf,
                    offset: 0,
                    size: NonZeroU64::new(std::mem::size_of::<PageShadowUniforms>() as u64),
                }),
            }],
        });

        let (dummy_texture, dummy_view) =
            create_pool_depth_texture(device, "relic-vsm-dummy", 1, 1);

        Self {
            pipeline,
            cutout_pipelines,
            clear_pipeline,
            page_uniform_buf,
            page_uniform_bg,
            uniform_stride,
            upload_scratch: Vec::new(),
            pool_texture: None,
            pool_generation: 0,
            _dummy_texture: dummy_texture,
            dummy_view,
        }
    }

    #[inline]
    pub(crate) fn pool_generation(&self) -> u64 {
        self.pool_generation
    }

    #[inline]
    pub(crate) fn has_pool(&self) -> bool {
        self.pool_texture.is_some()
    }

    pub(crate) fn release_pool(&mut self) {
        if self.pool_texture.take().is_some() {
            self.pool_generation = self.pool_generation.wrapping_add(1);
        }
    }

    /// Ensures the `Depth32Float` physical pool texture is allocated at `(width_px, height_px)`.
    ///
    /// When `cohost_spot_shadows` is `true`, allocates a square `2048 × 2048` texture so VSM
    /// physical tiles occupy the upper rows while up to `16` concurrent spot/point shadow tiles
    /// occupy the lower `y = 1024..2048` half of the same `Depth32Float` texture.
    pub(crate) fn ensure_pool(
        &mut self,
        device: &wgpu::Device,
        pool_cols: u32,
        pool_rows: u32,
        cohost_spot_shadows: bool,
    ) -> (u32, u32) {
        let max_dim = device.limits().max_texture_dimension_2d.max(256);
        let raw_w = (pool_cols * VSM_PAGE_TEXELS).min(max_dim);
        let raw_h = (pool_rows * VSM_PAGE_TEXELS).min(max_dim);
        let (target_w, target_h) = if cohost_spot_shadows {
            let side = 2048_u32.min(max_dim);
            (side, side)
        } else {
            (raw_w, raw_h)
        };
        let matches = self
            .pool_texture
            .as_ref()
            .is_some_and(|(w, h, _, _)| *w == target_w && *h == target_h);
        if !matches {
            let (tex, view) =
                create_pool_depth_texture(device, "relic-vsm-physical-pool", target_w, target_h);
            self.pool_texture = Some((target_w, target_h, tex, view));
            self.pool_generation = self.pool_generation.wrapping_add(1);
        }
        (target_w, target_h)
    }

    #[inline]
    pub(crate) fn atlas_view(&self) -> &wgpu::TextureView {
        self.pool_texture
            .as_ref()
            .map_or(&self.dummy_view, |(_, _, _, v)| v)
    }

    #[inline]
    pub(crate) fn atlas_dimensions(&self) -> (u32, u32) {
        self.pool_texture
            .as_ref()
            .map_or((1, 1), |(w, h, _, _)| (*w, *h))
    }

    /// Packs and uploads `dirty_jobs` matrices in a single contiguous `BufferUploader` write.
    pub(crate) fn upload_dirty_page_matrices(
        &mut self,
        uploader: &mut BufferUploader<'_>,
        dirty_jobs: &[DirtyPageJob],
    ) {
        if dirty_jobs.is_empty() {
            return;
        }
        let stride = self.uniform_stride as usize;
        let count = dirty_jobs.len().min(MAX_VSM_PHYSICAL_POOL_PAGES as usize);
        let total_bytes = count * stride;
        self.upload_scratch.clear();
        self.upload_scratch.resize(total_bytes, 0);
        for (i, job) in dirty_jobs.iter().take(count).enumerate() {
            let u = PageShadowUniforms {
                view_proj: job.view_proj.to_cols_array_2d(),
            };
            let dst =
                &mut self.upload_scratch[i * stride..i * stride + std::mem::size_of::<Mat4>()];
            dst.copy_from_slice(bytemuck::bytes_of(&u));
        }
        uploader.write_buffer(&self.page_uniform_buf, 0, &self.upload_scratch);
    }

    /// Rasterizes ONLY `dirty_pages` into their assigned `128 × 128` physical pool tiles inside a
    /// single `Depth32Float` render pass (`0` passes and `0` draws when `dirty_pages.is_empty()`!).
    pub(crate) fn encode_dirty_pages(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        full_clear: bool,
        dirty_pages: &[PreparedDirtyPage],
        batches: &BatchArena,
        material_bgs: &MaterialBindCache,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ActivePipe {
            None,
            DepthOnly,
            Cutout(bool),
        }

        if dirty_pages.is_empty() && !full_clear {
            return;
        }
        let Some((atlas_w, atlas_h, _, ref view)) = self.pool_texture else {
            return;
        };

        let load = if full_clear {
            wgpu::LoadOp::Clear(1.0)
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relic-vsm-paged-shadow-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let tile = VSM_PAGE_TEXELS;
        for (job_idx, page) in dirty_pages
            .iter()
            .enumerate()
            .take(MAX_VSM_PHYSICAL_POOL_PAGES as usize)
        {
            let px = page.phys_col * tile;
            let py = page.phys_row * tile;
            if px + tile > atlas_w || py + tile > atlas_h {
                continue;
            }
            pass.set_viewport(px as f32, py as f32, tile as f32, tile as f32, 0.0, 1.0);
            pass.set_scissor_rect(px, py, tile, tile);

            if !full_clear {
                pass.set_pipeline(&self.clear_pipeline);
                pass.draw(0..3, 0..1);
            }
            if page.draws.is_empty() {
                continue;
            }

            let dyn_offset = (job_idx as u32) * self.uniform_stride;
            let mut active_pipe = ActivePipe::None;
            let mut active_batch_ptr = 0_usize;
            let mut active_mat_ptr = 0_usize;

            for draw in &page.draws {
                let Some(batch) = batches.get_id(draw.batch_id) else {
                    continue;
                };
                if let Some((tex, double_sided)) = draw.cutout {
                    if active_pipe != ActivePipe::Cutout(double_sided) {
                        pass.set_pipeline(&self.cutout_pipelines[usize::from(double_sided)]);
                        pass.set_bind_group(0, &self.page_uniform_bg, &[dyn_offset]);
                        active_pipe = ActivePipe::Cutout(double_sided);
                        active_mat_ptr = 0;
                    }
                    let mat_bg = material_bgs.get(tex);
                    batch.pass.draw_shadow_cutout_tracked(
                        &mut pass,
                        mat_bg,
                        draw.range.clone(),
                        &mut active_batch_ptr,
                        &mut active_mat_ptr,
                    );
                } else {
                    if active_pipe != ActivePipe::DepthOnly {
                        pass.set_pipeline(&self.pipeline);
                        pass.set_bind_group(0, &self.page_uniform_bg, &[dyn_offset]);
                        active_pipe = ActivePipe::DepthOnly;
                    }
                    batch.pass.draw_shadow_tracked(
                        &mut pass,
                        draw.range.clone(),
                        &mut active_batch_ptr,
                    );
                }
            }
        }
    }
}

fn create_pool_depth_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    });
    (tex, view)
}
