//! Hardware-instanced octahedral / hemioctahedral foliage & prop impostor pass ([`ImpostorPass`],
//! [`GpuImpostorAtlas`], [`GpuImpostorInstance`], [`ImpostorUniforms`]).
//!
//! Renders dense distant trees and props as single camera-facing 4-vertex quads (`2` triangles per
//! instance) sampling a multi-view [`relic_core::ImpostorAtlas`] with 3-cell simplex barycentric
//! view blending, ray-plane depth parallax, dynamic 3D normal lighting, directional CSM shadows,
//! and `@builtin(frag_depth)` 3D depth perturbation — requiring only [`wgpu::Features::empty()`].

mod types;
mod wgsl;

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use relic_core::{Camera, ImpostorAtlas, OctahedralMode};
pub(crate) use types::build_uniforms;
pub use types::{GpuImpostorInstance, ImpostorDrawParams, ImpostorUniforms};
use wgpu::util::DeviceExt;

use crate::color_hook::ColorHookBinding;
use crate::context::{TargetFormats, color_target, uniform_entry};
use crate::shadow::{GpuShadowSlot, ShadowAtlas};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ImpostorQuadVertex {
    quad: [f32; 2],
}

const IMPOSTOR_QUAD_VERTICES: [ImpostorQuadVertex; 4] = [
    ImpostorQuadVertex { quad: [-1.0, -1.0] },
    ImpostorQuadVertex { quad: [1.0, -1.0] },
    ImpostorQuadVertex { quad: [1.0, 1.0] },
    ImpostorQuadVertex { quad: [-1.0, 1.0] },
];

const IMPOSTOR_QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

const QUAD_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
const IMPOSTOR_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32x4
];

/// Uploaded GPU texture pair and `@group(1)` bind group for an [`ImpostorAtlas`].
#[derive(Debug)]
pub struct GpuImpostorAtlas {
    bind_group: wgpu::BindGroup,
    pub(crate) mode: OctahedralMode,
    pub(crate) grid_size: u32,
    pub(crate) tile_size: u32,
    center: Vec3,
    radius: f32,
}

impl GpuImpostorAtlas {
    /// Spherical grid parameterization of this atlas.
    #[inline]
    pub fn mode(&self) -> OctahedralMode {
        self.mode
    }

    /// Number of tiles per axis (`2..=16`).
    #[inline]
    pub fn grid_size(&self) -> u32 {
        self.grid_size
    }

    /// Texel width/height of each tile.
    #[inline]
    pub fn tile_size(&self) -> u32 {
        self.tile_size
    }

    /// Local-space bounding-sphere center.
    #[inline]
    pub fn center(&self) -> Vec3 {
        self.center
    }

    /// Local-space bounding-sphere radius.
    #[inline]
    pub fn radius(&self) -> f32 {
        self.radius
    }

    /// `@group(1)` texture bind group bound by [`ImpostorPass::draw`].
    #[inline]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }
}

/// Hardware-instanced octahedral impostor GPU render pass.
#[derive(Debug)]
pub struct ImpostorPass {
    hook: Option<ColorHookBinding>,
    formats: TargetFormats,
    scene_bgl: wgpu::BindGroupLayout,
    atlas_bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    instance_capacity: usize,
    instance_count: u32,
    uniform_buf: wgpu::Buffer,
    uniform_stride: u64,
    uniform_slot_capacity: usize,
    scene_bg: Option<wgpu::BindGroup>,
    scene_bg_shadow_gen: u64,
    dummy_shadow_view: wgpu::TextureView,
    dummy_shadow_sampler: wgpu::Sampler,
    atlas_sampler: wgpu::Sampler,
}

fn create_impostor_pipeline(
    device: &wgpu::Device,
    scene_bgl: &wgpu::BindGroupLayout,
    atlas_bgl: &wgpu::BindGroupLayout,
    formats: TargetFormats,
    hook: Option<&ColorHookBinding>,
) -> wgpu::RenderPipeline {
    let wgsl_src = wgsl::build_impostor_wgsl();
    let shader = crate::shader_module::create(
        device,
        "relic-impostor-shader",
        &wgsl_src,
        hook.map(|h| h.shader(0)),
        None,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("relic-impostor-pl"),
        bind_group_layouts: &[Some(scene_bgl), Some(atlas_bgl)],
        immediate_size: 0,
    });
    let buffers = [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ImpostorQuadVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &QUAD_VERTEX_ATTRS,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuImpostorInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &IMPOSTOR_INSTANCE_ATTRS,
        }),
    ];
    formats.create_pipeline(
        device,
        &wgpu::RenderPipelineDescriptor {
            label: Some("relic-impostor-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        },
    )
}

impl ImpostorPass {
    /// Creates an octahedral impostor pass targeting `formats` with initial capacity for
    /// `capacity` instances.
    pub fn new(device: &wgpu::Device, formats: TargetFormats, capacity: usize) -> Self {
        Self::with_hook(device, formats, capacity, None)
    }

    pub(crate) fn with_hook(
        device: &wgpu::Device,
        formats: TargetFormats,
        capacity: usize,
        hook: Option<&ColorHookBinding>,
    ) -> Self {
        let min_align = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let raw_u_size = std::mem::size_of::<ImpostorUniforms>() as u64;
        let uniform_stride = raw_u_size.div_ceil(min_align) * min_align;
        let uniform_slot_capacity = 8_usize;

        let mut u_entry = uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT);
        if let wgpu::BindingType::Buffer {
            has_dynamic_offset,
            min_binding_size,
            ..
        } = &mut u_entry.ty
        {
            *has_dynamic_offset = true;
            *min_binding_size = wgpu::BufferSize::new(raw_u_size);
        }
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-impostor-scene-bgl"),
            entries: &ColorHookBinding::with_layout_entry(
                hook,
                &[
                    u_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            ),
        });

        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-impostor-atlas-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
            ],
        });

        let pipeline = create_impostor_pipeline(device, &scene_bgl, &atlas_bgl, formats, hook);
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-impostor-quad-vb"),
            contents: bytemuck::cast_slice(&IMPOSTOR_QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-impostor-quad-ib"),
            contents: bytemuck::cast_slice(&IMPOSTOR_QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        let instance_capacity = capacity.max(1);
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-impostor-instances"),
            size: (instance_capacity * std::mem::size_of::<GpuImpostorInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-impostor-uniforms"),
            size: uniform_stride * (uniform_slot_capacity as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-impostor-dummy-shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_shadow_view = dummy_shadow.create_view(&Default::default());
        let dummy_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-impostor-dummy-shadow-sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("relic-impostor-atlas-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            hook: hook.cloned(),
            formats,
            scene_bgl,
            atlas_bgl,
            pipeline,
            vertex_buf,
            index_buf,
            instance_buf,
            instance_capacity,
            instance_count: 0,
            uniform_buf,
            uniform_stride,
            uniform_slot_capacity,
            scene_bg: None,
            scene_bg_shadow_gen: u64::MAX,
            dummy_shadow_view,
            dummy_shadow_sampler,
            atlas_sampler,
        }
    }

    /// Rebuilds the render pipeline in place when `formats` changes.
    pub fn ensure_formats(&mut self, device: &wgpu::Device, formats: TargetFormats) {
        if self.formats != formats {
            self.formats = formats;
            self.pipeline = create_impostor_pipeline(
                device,
                &self.scene_bgl,
                &self.atlas_bgl,
                formats,
                self.hook.as_ref(),
            );
        }
    }

    /// Uploads an [`ImpostorAtlas`] to the GPU and returns its [`GpuImpostorAtlas`] handle.
    pub fn upload_atlas(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &ImpostorAtlas,
    ) -> GpuImpostorAtlas {
        let upload_map = |label: &str, tex: &relic_core::Texture2D, format| {
            let (w, h) = (tex.width().max(1), tex.height().max(1));
            let gpu_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let bytes = tex.rgba();
            if bytes.len() == (w * h * 4) as usize {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &gpu_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
            gpu_tex.create_view(&Default::default())
        };

        let albedo_view = upload_map(
            "relic-impostor-albedo-atlas",
            &atlas.albedo_alpha,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let normal_depth_view = upload_map(
            "relic-impostor-normal-depth-atlas",
            &atlas.normal_depth,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-impostor-atlas-bg"),
            layout: &self.atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.atlas_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&normal_depth_view),
                },
            ],
        });
        GpuImpostorAtlas {
            bind_group,
            mode: atlas.mode,
            grid_size: atlas.grid_size,
            tile_size: atlas.tile_size,
            center: atlas.center,
            radius: atlas.radius,
        }
    }

    /// Grows the GPU instance buffer (rounding up to a power of two) when `needed` exceeds capacity.
    pub fn ensure_instance_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.instance_capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(1);
        self.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-impostor-instances"),
            size: (new_cap * std::mem::size_of::<GpuImpostorInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.instance_capacity = new_cap;
    }

    pub(crate) fn ensure_uniform_slots(&mut self, device: &wgpu::Device, slots: usize) {
        if slots <= self.uniform_slot_capacity {
            return;
        }
        let new_cap = slots.next_power_of_two().max(8);
        self.uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-impostor-uniforms"),
            size: self.uniform_stride * (new_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.uniform_slot_capacity = new_cap;
        self.scene_bg = None;
    }

    pub(crate) fn bind_shadow_source(
        &mut self,
        device: &wgpu::Device,
        shadow_atlas: Option<&ShadowAtlas>,
    ) {
        let shadow_gen = shadow_atlas.map_or(u64::MAX - 1, ShadowAtlas::atlas_generation);
        if self.scene_bg.is_some() && self.scene_bg_shadow_gen == shadow_gen {
            return;
        }
        let (view, sampler) = match shadow_atlas {
            Some(sa) => (sa.view(), sa.sampler()),
            None => (&self.dummy_shadow_view, &self.dummy_shadow_sampler),
        };
        let raw_u_size = std::mem::size_of::<ImpostorUniforms>() as u64;
        self.scene_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-impostor-scene-bg"),
            layout: &self.scene_bgl,
            entries: &ColorHookBinding::with_entry(
                self.hook.as_ref(),
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.uniform_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(raw_u_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            ),
        }));
        self.scene_bg_shadow_gen = shadow_gen;
    }

    /// Uploads instances and slot-0 uniforms for standalone direct rendering without [`crate::Renderer`].
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        atlas: &GpuImpostorAtlas,
        params: &ImpostorDrawParams,
        instances: &[GpuImpostorInstance],
    ) -> u32 {
        self.ensure_instance_capacity(device, instances.len());
        self.bind_shadow_source(device, None);
        let uniforms = build_uniforms(
            camera,
            atlas,
            params,
            [GpuShadowSlot::default(); 4],
            0,
            [0.0; 4],
            1.0,
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let n = instances.len().min(self.instance_capacity);
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.instance_count = n as u32;
        self.instance_count
    }

    pub(crate) fn upload_instances_and_slot_uniforms(
        &mut self,
        queue: &wgpu::Queue,
        instances: &[GpuImpostorInstance],
        slot_uniforms: &[ImpostorUniforms],
    ) {
        for (slot, u) in slot_uniforms.iter().enumerate() {
            if slot < self.uniform_slot_capacity {
                queue.write_buffer(
                    &self.uniform_buf,
                    (slot as u64) * self.uniform_stride,
                    bytemuck::bytes_of(u),
                );
            }
        }
        let n = instances.len().min(self.instance_capacity);
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&instances[..n]));
        }
        self.instance_count = n as u32;
    }

    /// Records a standalone instanced impostor draw using uniform slot `0`.
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        atlas: &GpuImpostorAtlas,
        range: Range<u32>,
    ) {
        self.draw_slot(pass, atlas, 0, range);
    }

    pub(crate) fn draw_slot(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        atlas: &GpuImpostorAtlas,
        uniform_slot: usize,
        range: Range<u32>,
    ) {
        let start = range.start.min(self.instance_count);
        let end = range.end.min(self.instance_count);
        if start >= end || uniform_slot >= self.uniform_slot_capacity {
            return;
        }
        let Some(scene_bg) = &self.scene_bg else {
            return;
        };
        let dyn_offset = ((uniform_slot as u64) * self.uniform_stride) as u32;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, scene_bg, &[dyn_offset]);
        pass.set_bind_group(1, &atlas.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, start..end);
    }
}

/// Returns the WGSL shader module `(label, wgsl)` of [`ImpostorPass`] for cross-backend
/// MSL/SPIR-V/HLSL validation.
pub fn cross_backend_wgsl_sources() -> Vec<(&'static str, String)> {
    vec![("impostor/octahedral", wgsl::build_impostor_wgsl())]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impostor_gpu_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<GpuImpostorInstance>(), 48);
        assert_eq!(std::mem::size_of::<GpuImpostorInstance>() % 16, 0);
        assert_eq!(std::mem::size_of::<ImpostorUniforms>(), 576);
        assert_eq!(std::mem::size_of::<ImpostorUniforms>() % 16, 0);
    }
}
