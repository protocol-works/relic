//! Multi-mesh, multi-texture indirect batching (`BindlessDrawBatch`) and single-call
//! `RenderPass::multi_draw_indexed_indirect(_count)` execution (`BindlessMeshPass`).

use std::num::NonZeroU32;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use relic_core::color::hex_rgb;
use relic_core::{Camera, MeshData, Transform};
use wgpu::util::DeviceExt;

use super::BindlessTextureTable;
use super::wgsl::build_bindless_mesh_wgsl;
use crate::context::{
    TargetFormats, color_target, supports_bindless_textures, supports_multi_draw_indirect_count,
    uniform_entry,
};
use crate::mesh::{GpuVertex, VERTEX_ATTRS};

const INITIAL_VERTEX_CAPACITY: usize = 64;
const INITIAL_INDEX_CAPACITY: usize = 128;
const INITIAL_INSTANCE_CAPACITY: usize = 16;
const INITIAL_INDIRECT_CAPACITY: usize = 16;

/// Opaque handle referencing a [`MeshData`] geometry packed inside a [`BindlessDrawBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindlessMeshId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BindlessMeshSlice {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
}

/// Per-instance GPU vertex record (`112` bytes, 16-byte aligned) pairing a world transform, linear
/// RGBA tint, UV scale/offset, and [`BindlessTextureTable`] slot index.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BindlessDrawInstance {
    /// Column 0 of the 4×4 object-to-world matrix.
    pub model_col0: [f32; 4],
    /// Column 1 of the 4×4 object-to-world matrix.
    pub model_col1: [f32; 4],
    /// Column 2 of the 4×4 object-to-world matrix.
    pub model_col2: [f32; 4],
    /// Column 3 (translation) of the 4×4 object-to-world matrix.
    pub model_col3: [f32; 4],
    /// **Linear** RGBA tint multiplied against the sampled bindless texture (`[1.0; 4]` = untinted).
    pub color: [f32; 4],
    /// `[scale_u, scale_v, offset_u, offset_v]` UV transform (`[1.0, 1.0, 0.0, 0.0]` = identity).
    pub uv_scale_offset: [f32; 4],
    /// `[texture_slot, 0, 0, 0]` indexing into the bound [`BindlessTextureTable`].
    pub slot_meta: [u32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<BindlessDrawInstance>() == 112);
    assert!(std::mem::size_of::<BindlessDrawInstance>().is_multiple_of(16));
    assert!(std::mem::offset_of!(BindlessDrawInstance, model_col0) == 0);
    assert!(std::mem::offset_of!(BindlessDrawInstance, model_col1) == 16);
    assert!(std::mem::offset_of!(BindlessDrawInstance, model_col2) == 32);
    assert!(std::mem::offset_of!(BindlessDrawInstance, model_col3) == 48);
    assert!(std::mem::offset_of!(BindlessDrawInstance, color) == 64);
    assert!(std::mem::offset_of!(BindlessDrawInstance, uv_scale_offset) == 80);
    assert!(std::mem::offset_of!(BindlessDrawInstance, slot_meta) == 96);
};

const INSTANCE_ATTRS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Uint32x4,
];

impl Default for BindlessDrawInstance {
    fn default() -> Self {
        Self::from_matrix(Mat4::IDENTITY, 0)
    }
}

impl BindlessDrawInstance {
    /// Creates an untinted draw instance from a [`Transform`] and a [`BindlessTextureTable`] slot.
    #[inline]
    pub fn new(transform: Transform, texture_slot: u32) -> Self {
        Self::from_matrix(transform.local_matrix(), texture_slot)
    }

    /// Creates an untinted draw instance from an object-to-world [`Mat4`] and a
    /// [`BindlessTextureTable`] slot.
    #[inline]
    pub fn from_matrix(matrix: Mat4, texture_slot: u32) -> Self {
        let cols = matrix.to_cols_array_2d();
        Self {
            model_col0: cols[0],
            model_col1: cols[1],
            model_col2: cols[2],
            model_col3: cols[3],
            color: [1.0, 1.0, 1.0, 1.0],
            uv_scale_offset: [1.0, 1.0, 0.0, 0.0],
            slot_meta: [texture_slot, 0, 0, 0],
        }
    }

    /// Sets the **linear** RGBA tint multiplier.
    #[inline]
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 4]) -> Self {
        self.color = color;
        self
    }

    /// Sets the tint from a `0xRRGGBB` sRGB hex literal (decoded to linear RGB) and linear `alpha`.
    #[inline]
    #[must_use]
    pub fn with_color_hex(mut self, hex: u32, alpha: f32) -> Self {
        let [r, g, b] = hex_rgb(hex);
        self.color = [r, g, b, alpha];
        self
    }

    /// Sets the UV tiling `scale` and `offset`.
    #[inline]
    #[must_use]
    pub const fn with_uv_scale_offset(mut self, scale: Vec2, offset: Vec2) -> Self {
        self.uv_scale_offset = [scale.x, scale.y, offset.x, offset.y];
        self
    }

    /// Overrides the [`BindlessTextureTable`] slot index.
    #[inline]
    #[must_use]
    pub const fn with_texture_slot(mut self, texture_slot: u32) -> Self {
        self.slot_meta[0] = texture_slot;
        self
    }

    /// Returns the assigned [`BindlessTextureTable`] slot index.
    #[inline]
    pub const fn texture_slot(&self) -> u32 {
        self.slot_meta[0]
    }
}

/// Scene lighting parameters evaluated by [`BindlessMeshPass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BindlessLighting {
    /// Unit world-space direction **toward** the directional light.
    pub light_dir: Vec3,
    /// **Linear** RGB directional light tint.
    pub light_color: [f32; 3],
    /// Directional Lambertian intensity (`0.0` disables directional shading).
    pub light_intensity: f32,
    /// Uniform ambient multiplier (`1.0` with `light_intensity = 0.0` yields unlit albedo × tint).
    pub ambient: f32,
}

impl Default for BindlessLighting {
    fn default() -> Self {
        Self::unlit()
    }
}

impl BindlessLighting {
    /// Unlit shading (`ambient = 1.0`, `light_intensity = 0.0`): outputs exact `albedo * tint`.
    #[inline]
    pub const fn unlit() -> Self {
        Self {
            light_dir: Vec3::Y,
            light_color: [1.0, 1.0, 1.0],
            light_intensity: 0.0,
            ambient: 1.0,
        }
    }

    /// Directional + ambient Lambertian shading (`ambient + light_color * light_intensity * N·L`).
    #[inline]
    pub fn directional(
        light_dir: Vec3,
        light_color: [f32; 3],
        light_intensity: f32,
        ambient: f32,
    ) -> Self {
        let dir = light_dir.try_normalize().unwrap_or(Vec3::Y);
        Self {
            light_dir: dir,
            light_color,
            light_intensity: light_intensity.max(0.0),
            ambient: ambient.max(0.0),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BindlessSceneUniforms {
    view_proj: [[f32; 4]; 4],
    light_dir_ambient: [f32; 4],
    light_color_intensity: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<BindlessSceneUniforms>() == 96);
    assert!(std::mem::size_of::<BindlessSceneUniforms>().is_multiple_of(16));
};

/// Retained multi-mesh vertex/index atlas and per-frame indirect draw command builder for
/// [`BindlessMeshPass`].
///
/// Register meshes once via [`Self::add_mesh`], then each frame call [`Self::clear_draws`] and
/// [`Self::push_draw`] / [`Self::push_instanced`] — steady-state frames reuse existing `Vec`
/// capacities with zero heap allocations.
#[derive(Debug, Default)]
pub struct BindlessDrawBatch {
    meshes: Vec<BindlessMeshSlice>,
    vertices: Vec<GpuVertex>,
    indices: Vec<u16>,
    geometry_revision: u64,
    instances: Vec<BindlessDrawInstance>,
    indirect_args: Vec<wgpu::DrawIndexedIndirectArgs>,
}

impl BindlessDrawBatch {
    /// Creates an empty batch.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Packs `mesh` into the shared compressed-vertex and `u16`-index atlas, returning its
    /// [`BindlessMeshId`] (or `None` if `mesh` has no triangles or exceeds `i32`/`u32` atlas
    /// bounds).
    pub fn add_mesh(&mut self, mesh: &MeshData) -> Option<BindlessMeshId> {
        if mesh.is_empty() {
            return None;
        }
        let base_vertex = i32::try_from(self.vertices.len()).ok()?;
        let new_vert_len = self.vertices.len().checked_add(mesh.vertices.len())?;
        let _ = i32::try_from(new_vert_len).ok()?;

        let first_index = u32::try_from(self.indices.len()).ok()?;
        let index_count = u32::try_from(mesh.indices.len()).ok()?;
        let _ = first_index.checked_add(index_count)?;

        self.vertices
            .extend(mesh.vertices.iter().map(GpuVertex::from_mesh_vertex));
        self.indices.extend_from_slice(&mesh.indices);

        let id = BindlessMeshId(self.meshes.len());
        self.meshes.push(BindlessMeshSlice {
            first_index,
            index_count,
            base_vertex,
        });
        self.geometry_revision = self.geometry_revision.wrapping_add(1).max(1);
        Some(id)
    }

    /// Clears all packed meshes and queued draw commands while retaining allocated capacities.
    pub fn clear_meshes(&mut self) {
        self.meshes.clear();
        self.vertices.clear();
        self.indices.clear();
        self.clear_draws();
        self.geometry_revision = self.geometry_revision.wrapping_add(1).max(1);
    }

    /// Clears only the queued per-frame draw instances and indirect records, retaining both
    /// registered meshes and allocated `Vec` capacities (zero steady-state heap allocations).
    #[inline]
    pub fn clear_draws(&mut self) {
        self.instances.clear();
        self.indirect_args.clear();
    }

    /// Appends a single-instance indirect draw command for `mesh` (`false` if `mesh` is invalid
    /// or `u32` instance capacity would overflow).
    #[inline]
    pub fn push_draw(&mut self, mesh: BindlessMeshId, instance: BindlessDrawInstance) -> bool {
        self.push_instanced(mesh, std::slice::from_ref(&instance))
    }

    /// Appends one multi-instance indirect draw command covering `instances` of `mesh` (`false` if
    /// `instances` is empty, `mesh` is invalid, or `u32` capacity would overflow).
    pub fn push_instanced(
        &mut self,
        mesh: BindlessMeshId,
        instances: &[BindlessDrawInstance],
    ) -> bool {
        if instances.is_empty() {
            return false;
        }
        let Some(&slice) = self.meshes.get(mesh.0) else {
            return false;
        };
        let Ok(first_instance) = u32::try_from(self.instances.len()) else {
            return false;
        };
        let Ok(instance_count) = u32::try_from(instances.len()) else {
            return false;
        };
        if first_instance.checked_add(instance_count).is_none()
            || u32::try_from(self.indirect_args.len())
                .ok()
                .and_then(|n| n.checked_add(1))
                .is_none()
        {
            return false;
        }
        self.instances.extend_from_slice(instances);
        self.indirect_args.push(wgpu::DrawIndexedIndirectArgs {
            index_count: slice.index_count,
            instance_count,
            first_index: slice.first_index,
            base_vertex: slice.base_vertex,
            first_instance,
        });
        true
    }

    /// Number of distinct meshes packed in this batch.
    #[inline]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Number of indirect sub-draw commands queued since the last [`Self::clear_draws`].
    #[inline]
    pub fn draw_count(&self) -> u32 {
        self.indirect_args.len() as u32
    }

    /// Total instances queued across all indirect sub-draw commands.
    #[inline]
    pub fn instance_count(&self) -> u32 {
        self.instances.len() as u32
    }

    /// Queued per-instance records.
    #[inline]
    pub fn instances(&self) -> &[BindlessDrawInstance] {
        &self.instances
    }

    /// Queued 20-byte `DrawIndexedIndirectArgs` records.
    #[inline]
    pub fn indirect_args(&self) -> &[wgpu::DrawIndexedIndirectArgs] {
        &self.indirect_args
    }
}

/// Opt-in multi-draw indirect mesh pass rendering arbitrarily many differently-textured indexed
/// meshes with **one** [`BindlessTextureTable`] bind group and **one**
/// `RenderPass::multi_draw_indexed_indirect` (or `multi_draw_indexed_indirect_count` when
/// [`supports_multi_draw_indirect_count`] holds on the device) call.
#[derive(Debug)]
pub struct BindlessMeshPass {
    pipeline: wgpu::RenderPipeline,
    scene_buf: wgpu::Buffer,
    scene_bg: wgpu::BindGroup,
    vertex_buf: wgpu::Buffer,
    vertex_cap: usize,
    index_buf: wgpu::Buffer,
    index_cap: usize,
    uploaded_geometry_revision: u64,
    instance_buf: wgpu::Buffer,
    instance_cap: usize,
    indirect_buf: wgpu::Buffer,
    indirect_cap: usize,
    count_buf: wgpu::Buffer,
    table_capacity: NonZeroU32,
    supports_mdi_count: bool,
    active_draw_count: u32,
}

impl BindlessMeshPass {
    /// Creates a bindless multi-draw indirect pass matching `formats` and `table`'s slot count
    /// with back-face culling enabled (`Some(wgpu::Face::Back)`), or returns `None` when
    /// [`supports_bindless_textures`] is `false` on `device`.
    pub fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        table: &BindlessTextureTable,
    ) -> Option<Self> {
        Self::try_new_with_cull_mode(device, formats, table, Some(wgpu::Face::Back))
    }

    /// Creates a bindless multi-draw indirect pass with an explicit `cull_mode` (`None` renders
    /// double-sided geometry), returning `None` when [`supports_bindless_textures`] is `false`.
    pub fn try_new_with_cull_mode(
        device: &wgpu::Device,
        formats: TargetFormats,
        table: &BindlessTextureTable,
        cull_mode: Option<wgpu::Face>,
    ) -> Option<Self> {
        if !supports_bindless_textures(device) {
            return None;
        }
        let table_capacity = table.capacity_nonzero();
        let wgsl = build_bindless_mesh_wgsl(table_capacity);
        let shader =
            crate::shader_module::create(device, "relic-bindless-mesh-shader", &wgsl, None, None);

        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-bindless-scene-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let scene_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-bindless-scene-ubo"),
            contents: bytemuck::bytes_of(&BindlessSceneUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-bindless-scene-bg"),
            layout: &scene_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_buf.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-bindless-mesh-pl"),
            bind_group_layouts: &[Some(&scene_layout), Some(table.layout())],
            immediate_size: 0,
        });

        let targets = color_target(formats.color, None);
        let vertex_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<BindlessDrawInstance>() as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            }),
        ];
        let pipeline = formats.create_pipeline(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("relic-bindless-mesh-pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
                multisample: formats.multisample(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            },
        );

        let vertex_buf = alloc_buffer::<GpuVertex>(
            device,
            "relic-bindless-vertices",
            INITIAL_VERTEX_CAPACITY,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let index_buf = alloc_buffer::<u16>(
            device,
            "relic-bindless-indices",
            INITIAL_INDEX_CAPACITY,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );
        let instance_buf = alloc_buffer::<BindlessDrawInstance>(
            device,
            "relic-bindless-instances",
            INITIAL_INSTANCE_CAPACITY,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let indirect_buf = alloc_buffer::<wgpu::DrawIndexedIndirectArgs>(
            device,
            "relic-bindless-indirect-args",
            INITIAL_INDIRECT_CAPACITY,
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-bindless-draw-count"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        });

        Some(Self {
            pipeline,
            scene_buf,
            scene_bg,
            vertex_buf,
            vertex_cap: INITIAL_VERTEX_CAPACITY,
            index_buf,
            index_cap: INITIAL_INDEX_CAPACITY,
            uploaded_geometry_revision: 0,
            instance_buf,
            instance_cap: INITIAL_INSTANCE_CAPACITY,
            indirect_buf,
            indirect_cap: INITIAL_INDIRECT_CAPACITY,
            count_buf,
            table_capacity,
            supports_mdi_count: supports_multi_draw_indirect_count(device),
            active_draw_count: 0,
        })
    }

    /// Slot count of the [`BindlessTextureTable`] this pass's shader was compiled against.
    #[inline]
    pub fn table_capacity(&self) -> u32 {
        self.table_capacity.get()
    }

    /// Whether [`Self::draw`] dispatches `RenderPass::multi_draw_indexed_indirect_count` (`true`)
    /// or `RenderPass::multi_draw_indexed_indirect` (`false`).
    #[inline]
    pub fn supports_indirect_count(&self) -> bool {
        self.supports_mdi_count
    }

    /// Number of indirect sub-draw commands uploaded for the active frame.
    #[inline]
    pub fn active_draw_count(&self) -> u32 {
        self.active_draw_count
    }

    /// Uploads camera/lighting uniforms, any newly registered geometry in `batch`, and the
    /// active frame's per-instance records + indirect draw arguments.
    ///
    /// Steady-state frames whose vertex, index, instance, and draw counts fit within existing GPU
    /// buffer capacities perform zero buffer reallocations and zero CPU heap allocations.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        lighting: BindlessLighting,
        batch: &BindlessDrawBatch,
    ) {
        let uniforms = BindlessSceneUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            light_dir_ambient: [
                lighting.light_dir.x,
                lighting.light_dir.y,
                lighting.light_dir.z,
                lighting.ambient,
            ],
            light_color_intensity: [
                lighting.light_color[0],
                lighting.light_color[1],
                lighting.light_color[2],
                lighting.light_intensity,
            ],
        };
        queue.write_buffer(&self.scene_buf, 0, bytemuck::bytes_of(&uniforms));

        if batch.vertices.is_empty()
            || batch.indices.is_empty()
            || batch.instances.is_empty()
            || batch.indirect_args.is_empty()
        {
            self.active_draw_count = 0;
            return;
        }

        if self.uploaded_geometry_revision != batch.geometry_revision {
            if batch.vertices.len() > self.vertex_cap {
                self.vertex_cap = next_capacity(self.vertex_cap, batch.vertices.len());
                self.vertex_buf = alloc_buffer::<GpuVertex>(
                    device,
                    "relic-bindless-vertices",
                    self.vertex_cap,
                    wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                );
            }
            if batch.indices.len() > self.index_cap {
                self.index_cap = next_capacity(self.index_cap, batch.indices.len());
                self.index_buf = alloc_buffer::<u16>(
                    device,
                    "relic-bindless-indices",
                    self.index_cap,
                    wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                );
            }
            queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&batch.vertices));
            queue.write_buffer(&self.index_buf, 0, bytemuck::cast_slice(&batch.indices));
            self.uploaded_geometry_revision = batch.geometry_revision;
        }

        if batch.instances.len() > self.instance_cap {
            self.instance_cap = next_capacity(self.instance_cap, batch.instances.len());
            self.instance_buf = alloc_buffer::<BindlessDrawInstance>(
                device,
                "relic-bindless-instances",
                self.instance_cap,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            );
        }
        if batch.indirect_args.len() > self.indirect_cap {
            self.indirect_cap = next_capacity(self.indirect_cap, batch.indirect_args.len());
            self.indirect_buf = alloc_buffer::<wgpu::DrawIndexedIndirectArgs>(
                device,
                "relic-bindless-indirect-args",
                self.indirect_cap,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            );
        }

        queue.write_buffer(
            &self.instance_buf,
            0,
            bytemuck::cast_slice(&batch.instances),
        );
        queue.write_buffer(
            &self.indirect_buf,
            0,
            bytemuck::cast_slice(&batch.indirect_args),
        );
        self.active_draw_count = batch.draw_count();
        if self.supports_mdi_count {
            queue.write_buffer(
                &self.count_buf,
                0,
                bytemuck::bytes_of(&self.active_draw_count),
            );
        }
    }

    /// Renders all uploaded sub-draws in **one** bindless texture-array bind and **one**
    /// `RenderPass::multi_draw_indexed_indirect` (or `multi_draw_indexed_indirect_count` when
    /// supported by the device) call.
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        table_bind_group: &'a wgpu::BindGroup,
    ) {
        if self.active_draw_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.scene_bg, &[]);
        pass.set_bind_group(1, table_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        if self.supports_mdi_count {
            pass.multi_draw_indexed_indirect_count(
                &self.indirect_buf,
                0,
                &self.count_buf,
                0,
                self.active_draw_count,
            );
        } else {
            pass.multi_draw_indexed_indirect(&self.indirect_buf, 0, self.active_draw_count);
        }
    }

    /// Renders up to `max_count` sub-draws from an external `indirect_buffer` (and GPU
    /// `count_buffer` when [`Self::supports_indirect_count`] is `true`, falling back cleanly to
    /// `multi_draw_indexed_indirect(..., max_count)` otherwise).
    pub fn draw_indirect_count<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        table_bind_group: &'a wgpu::BindGroup,
        indirect_buffer: &'a wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
        count_buffer: &'a wgpu::Buffer,
        count_offset: wgpu::BufferAddress,
        max_count: u32,
    ) {
        if max_count == 0 || self.uploaded_geometry_revision == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.scene_bg, &[]);
        pass.set_bind_group(1, table_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, self.instance_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        if self.supports_mdi_count {
            pass.multi_draw_indexed_indirect_count(
                indirect_buffer,
                indirect_offset,
                count_buffer,
                count_offset,
                max_count,
            );
        } else {
            pass.multi_draw_indexed_indirect(indirect_buffer, indirect_offset, max_count);
        }
    }
}

fn next_capacity(current: usize, required: usize) -> usize {
    required
        .checked_next_power_of_two()
        .unwrap_or(required)
        .max(current.saturating_mul(2))
}

fn alloc_buffer<T>(
    device: &wgpu::Device,
    label: &str,
    capacity: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let elem_bytes = std::mem::size_of::<T>().max(1) as u64;
    let raw_bytes = (capacity.max(1) as u64).saturating_mul(elem_bytes);
    let aligned_bytes = (raw_bytes.max(4) + 3) & !3;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_bytes,
        usage,
        mapped_at_creation: false,
    })
}
