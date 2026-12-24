//! Zero-copy GPU Position-Based Dynamics (PBD) cloth simulation with `32 B` hot ping-pong compute
//! state, `Rgba32Float` Geometry-Image bicubic subdivision upsampling (`1..=4`, default `2`),
//! analytical vertex-shader tangent normals, collider anti-dip clamping, and 2D Laplacian
//! out-of-plane anti-kink bending ([`GpuSpringCloth`], [`ClothParams`], [`ClothPins`],
//! [`GpuClothVertex`]).

use std::num::NonZeroU64;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use relic_core::{Camera, Film, MeshData};
use relic_physics::PhysicsWorld;
use wgpu::util::DeviceExt;

use crate::context::{RenderError, TargetFormats, color_target, supports_compute};
use crate::film::{FilmUniforms, film_wgsl};
use crate::mesh::Lighting;

use super::cloth_wgsl::{
    CLOTH_COMPUTE_BINDINGS_WGSL, CLOTH_COMPUTE_BODY_WGSL, CLOTH_PACK_GEOM_WGSL, CLOTH_RENDER_WGSL,
};
use super::colliders::{
    COLLIDER_COMMON_FUNCS_WGSL, COLLIDER_COMMON_STRUCTS_WGSL, GpuBvhNode, GpuBvhTri,
    GpuColliderBody, GpuColliderState, GpuPrimitiveBank,
};
use super::taa_mask::reactive_mask_pipeline;
use super::{
    UNIFORM_RING_SLOTS, dynamic_uniform_entry, next_ring_offset, read_gpu_pod_slice,
    static_uniform_entry, storage_entry, uniform_ring_stride,
};

const CLOTH_WORKGROUP_SIZE: u32 = 64;

/// Packed CPU-readback vertex & simulation record for one [`GpuSpringCloth`] control-grid node
/// (64 bytes, 16-byte aligned).
///
/// Reconstructed on demand by [`GpuSpringCloth::read_vertices`] from the compact `32 B` GPU
/// simulation state with smooth area-weighted unit normals, implicit `(u, v)` coordinates, and
/// border-trimmed linear RGB vertex colors.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuClothVertex {
    /// `xyz` = world-space vertex position; `w` = inverse mass (`0.0` = pinned, `1.0` = free).
    pub pos_inv_mass: [f32; 4],
    /// `xyz` = world-space vertex velocity; `w` = reserved (`0.0`).
    pub prev_or_vel: [f32; 4],
    /// `xyz` = smooth area-weighted unit world normal; `w` = `u` texture coordinate (`0.0..=1.0`).
    pub normal_u: [f32; 4],
    /// `xyz` = **linear** RGB vertex color tint; `w` = `v` texture coordinate (`0.0..=1.0`).
    pub color_v: [f32; 4],
}

impl GpuClothVertex {
    /// World-space vertex position.
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.pos_inv_mass[0],
            self.pos_inv_mass[1],
            self.pos_inv_mass[2],
        )
    }

    /// Inverse mass (`0.0` when pinned).
    #[inline]
    pub fn inv_mass(&self) -> f32 {
        self.pos_inv_mass[3]
    }

    /// Smooth unit world normal.
    #[inline]
    pub fn normal(&self) -> Vec3 {
        Vec3::new(self.normal_u[0], self.normal_u[1], self.normal_u[2])
    }
}

/// Compact `32 B` hot GPU PBD ping-pong state (`50%` smaller than [`GpuClothVertex`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(super) struct GpuClothSimNode {
    /// `xyz` = world-space control-node position; `w` = inverse mass (`0.0` = pinned, `1.0` = free).
    pub(super) pos_inv_mass: [f32; 4],
    /// Substep scratch (`xyz` = strain-damped reference position, `w` = encoded contact/friction)
    /// finalized to (`xyz` = world velocity, `w` = active collider support flag `0.0` or `1.0`).
    pub(super) prev_or_vel: [f32; 4],
}

/// Boundary pinning constraint mode for [`GpuSpringCloth`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClothPins {
    /// Pins every vertex along the top edge (`row == 0`), forming a hanging curtain.
    #[default]
    TopEdge,
    /// Pins only the top-left `(0, 0)` and top-right `(cols - 1, 0)` corners, forming a draped
    /// canopy or cape.
    TopCorners,
    /// Pins every vertex along the vertical left edge (`col == 0`), forming a banner waving
    /// horizontally from a flagpole.
    LeftFlagpole,
}

/// Physical simulation, world placement, collision skin, anti-kink bending, bicubic upsampling,
/// and Cook-Torrance PBR material settings for [`GpuSpringCloth`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothParams {
    /// World-space translation offset applied when seeding initial cloth vertices
    /// (default [`Vec3::ZERO`]).
    pub origin: Vec3,
    /// Constant world-space gravitational acceleration (default `Vec3::new(0.0, -9.81, 0.0)`).
    pub gravity: Vec3,
    /// Mean world-space wind velocity driving aerodynamic pressure and drag
    /// (default `Vec3::new(4.5, 0.0, 0.6)`).
    pub wind: Vec3,
    /// Amplitude of traveling sinusoidal wind-gust turbulence (default `1.25`).
    pub wind_turbulence: f32,
    /// Structural Hooke spring stiffness coefficient (shear uses `0.45×`, bend uses `0.18×`;
    /// default `380.0`).
    pub stiffness: f32,
    /// Exponential velocity damping coefficient in `1/s` (default `2.8`).
    pub damping: f32,
    /// Surface collision skin offset in world units maintained above `TriMesh` triangles and
    /// rigid-body primitives so cloth facets never poke through colliders (default `0.035`).
    pub collision_margin: f32,
    /// Optional 3D sphere obstacle `(center, radius)` around which the cloth drapes smoothly
    /// (default `None`).
    pub sphere_collider: Option<(Vec3, f32)>,
    /// Out-of-plane 2D Laplacian anti-kink bending filter strength in `[0.0, 1.0]`
    /// (default `0.22`). Suppresses 1-vertex Nyquist `(-1)^c` sawtooth kinks while leaving
    /// macroscopic billowing wind waves undamped.
    pub bend_smoothing: f32,
    /// Vertex-shader Catmull-Rom bicubic render subdivision factor per control cell (`1..=4`,
    /// default `2` — rendering a `48×32` control grid as a silky `95×63` = `11,656`-triangle mesh
    /// at zero extra PBD compute cost).
    pub render_subdivision: u32,
    /// **Linear** RGB surface albedo for double-sided Cook-Torrance GGX shading
    /// (default `[0.82, 0.16, 0.22]`).
    pub albedo: [f32; 3],
    /// Metallic factor in `[0.0, 1.0]` (default `0.08`).
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]` (default `0.42`).
    pub roughness: f32,
}

impl Default for ClothParams {
    fn default() -> Self {
        Self::new()
    }
}

impl ClothParams {
    /// Default crimson fabric preset under Earth gravity, gentle breeze, `render_subdivision = 2`,
    /// and `bend_smoothing = 0.22`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            origin: Vec3::ZERO,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Vec3::new(4.5, 0.0, 0.6),
            wind_turbulence: 1.25,
            stiffness: 380.0,
            damping: 2.8,
            collision_margin: 0.035,
            sphere_collider: None,
            bend_smoothing: 0.22,
            render_subdivision: 2,
            albedo: [0.82, 0.16, 0.22],
            metallic: 0.08,
            roughness: 0.42,
        }
    }

    /// Sets [`Self::origin`] world-space initial translation offset.
    #[inline]
    #[must_use]
    pub const fn with_origin(mut self, origin: Vec3) -> Self {
        self.origin = origin;
        self
    }

    /// Sets [`Self::gravity`].
    #[inline]
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vec3) -> Self {
        self.gravity = gravity;
        self
    }

    /// Sets [`Self::wind`] and [`Self::wind_turbulence`].
    #[inline]
    #[must_use]
    pub const fn with_wind(mut self, wind: Vec3, turbulence: f32) -> Self {
        self.wind = wind;
        self.wind_turbulence = turbulence;
        self
    }

    /// Sets [`Self::stiffness`] and [`Self::damping`].
    #[inline]
    #[must_use]
    pub const fn with_springs(mut self, stiffness: f32, damping: f32) -> Self {
        self.stiffness = stiffness;
        self.damping = damping;
        self
    }

    /// Sets [`Self::collision_margin`] surface skin offset above `TriMesh` and rigid-body
    /// colliders.
    #[inline]
    #[must_use]
    pub const fn with_collision_margin(mut self, collision_margin: f32) -> Self {
        self.collision_margin = collision_margin;
        self
    }

    /// Sets [`Self::sphere_collider`] (`Some((center, radius))` enables smooth 3D sphere repulsion).
    #[inline]
    #[must_use]
    pub const fn with_sphere_collider(mut self, collider: Option<(Vec3, f32)>) -> Self {
        self.sphere_collider = collider;
        self
    }

    /// Sets [`Self::bend_smoothing`] (`0.0..=1.0`) out-of-plane 2D Laplacian anti-kink factor.
    #[inline]
    #[must_use]
    pub const fn with_bend_smoothing(mut self, factor: f32) -> Self {
        self.bend_smoothing = factor.clamp(0.0, 1.0);
        self
    }

    /// Sets [`Self::render_subdivision`] (`1..=4`) Geometry-Image Catmull-Rom bicubic render
    /// upsampling factor.
    #[inline]
    #[must_use]
    pub const fn with_render_subdivision(mut self, subdiv: u32) -> Self {
        self.render_subdivision = if subdiv < 1 {
            1
        } else if subdiv > 4 {
            4
        } else {
            subdiv
        };
        self
    }

    /// Sets PBR [`Self::albedo`], [`Self::metallic`], and [`Self::roughness`].
    #[inline]
    #[must_use]
    pub const fn with_material(mut self, albedo: [f32; 3], metallic: f32, roughness: f32) -> Self {
        self.albedo = albedo;
        self.metallic = metallic;
        self.roughness = roughness;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ClothSimUniforms {
    pub(super) grid_counts: [u32; 4],
    pub(super) rest_stiff_damp: [f32; 4],
    pub(super) gravity_dt: [f32; 4],
    pub(super) wind_turb: [f32; 4],
    pub(super) sphere: [f32; 4],
    pub(super) time_sweep: [f32; 4],
    pub(super) origin_frame_dt: [f32; 4],
    /// `[width, height, pins_code, bend_smoothing]`.
    pub(super) extent_pins: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ClothPackUniforms {
    /// `[cols, rows, vertex_count, row_stride_texels]`.
    pub(super) grid_stride: [u32; 4],
}

const fn cloth_pins_code(pins: ClothPins) -> f32 {
    match pins {
        ClothPins::TopEdge => 0.0,
        ClothPins::TopCorners => 1.0,
        ClothPins::LeftFlagpole => 2.0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct ClothDrawUniforms {
    pub(super) view_proj: [[f32; 4]; 4],
    pub(super) camera_pos: [f32; 4],
    pub(super) sun_dir_diffuse: [f32; 4],
    pub(super) sun_color_spec: [f32; 4],
    pub(super) ambient_rim: [f32; 4],
    pub(super) albedo_metallic: [f32; 4],
    pub(super) mat_fog: [f32; 4],
    pub(super) fog_color: [f32; 4],
    /// `[cols, rows, subdiv, render_cols]`.
    pub(super) grid_subdiv: [u32; 4],
    pub(super) film: FilmUniforms,
}

/// Zero-copy GPU Position-Based Dynamics (PBD) cloth simulator, `Rgba32Float` Geometry-Image
/// Catmull-Rom bicubic upsampler (`1..=4`, default `2`), and double-sided Cook-Torrance GGX 3D
/// renderer.
///
/// Ping-pongs compact `32 B` control nodes (`50%` less compute memory bandwidth than `64 B`
/// vertices) across `@workgroup_size(64)` substeps, then packs `(pos.xyz, contact_support_flag)`
/// once per frame into a `cols × rows` `Rgba32Float` Geometry Image texture sampled via
/// `textureLoad` in `@vertex` (**zero** storage buffers in `VERTEX`/`FRAGMENT` stages and
/// `wgpu::Features::empty()`).
#[derive(Debug)]
pub struct GpuSpringCloth {
    device: wgpu::Device,
    buffers: [wgpu::Buffer; 2],
    index_bufs: [OnceLock<wgpu::Buffer>; 4],
    geom_staging_buf: wgpu::Buffer,
    geom_bytes_per_row: u32,
    geom_texture: wgpu::Texture,
    geom_view: wgpu::TextureView,
    geom_tex_initialized: AtomicBool,
    initial_geom_texels: Vec<[f32; 4]>,
    sim_uniform_buf: wgpu::Buffer,
    sim_uniform_stride: u64,
    sim_slot_cursor: AtomicU32,
    sim_bgl: wgpu::BindGroupLayout,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    pack_bg: wgpu::BindGroup,
    colliders: GpuColliderState,
    predict_pipeline: wgpu::ComputePipeline,
    project_pipeline: wgpu::ComputePipeline,
    relax_pipeline: wgpu::ComputePipeline,
    polish_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    pack_pipeline: wgpu::ComputePipeline,
    draw_uniform_buf: wgpu::Buffer,
    draw_uniform_stride: u64,
    film: Option<Film>,
    draw_slot_cursor: AtomicU32,
    draw_bg: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    /// Shader and layout of the render pipeline, for the TAA reactive mask pipeline.
    mask_source: (wgpu::ShaderModule, wgpu::PipelineLayout),
    /// Built on the first [`Self::draw_taa_mask`].
    mask_pipeline: OnceLock<wgpu::RenderPipeline>,
    cols: u32,
    rows: u32,
    vertex_count: u32,
    width: f32,
    height: f32,
    seed_origin: Vec3,
    rest_dx: f32,
    rest_dy: f32,
    pins: ClothPins,
    params: ClothParams,
}

impl GpuSpringCloth {
    /// Allocates a `(cols × rows)` zero-copy GPU PBD cloth sheet of world dimensions `size`
    /// (`x` = width, `y` = height) for `formats`.
    ///
    /// Returns `None` gracefully when `!supports_compute(device)`, when `cols < 2` or `rows < 2`,
    /// or when the requested grid exceeds `device.limits()`.
    pub fn try_new(
        device: &wgpu::Device,
        formats: TargetFormats,
        cols: u32,
        rows: u32,
        size: Vec2,
        pins: ClothPins,
        params: ClothParams,
    ) -> Option<Self> {
        if !supports_compute(device) || cols < 2 || rows < 2 {
            return None;
        }
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < CLOTH_WORKGROUP_SIZE
            || limits.max_compute_workgroup_storage_size < 10_368
            || cols > limits.max_texture_dimension_2d
            || rows > limits.max_texture_dimension_2d
        {
            return None;
        }

        let vertex_count_u64 = u64::from(cols) * u64::from(rows);
        let node_stride = std::mem::size_of::<GpuClothSimNode>() as u64;
        let max_by_storage = limits.max_storage_buffer_binding_size / node_stride;
        let max_by_buffer = limits.max_buffer_size / node_stride;
        let max_by_dispatch = u64::from(limits.max_compute_workgroups_per_dimension)
            * u64::from(CLOTH_WORKGROUP_SIZE);
        let max_render_cols = u64::from(cols - 1) * 4 + 1;
        let max_render_rows = u64::from(rows - 1) * 4 + 1;
        let max_ib_bytes = (max_render_cols - 1) * (max_render_rows - 1) * 6 * 4;
        let geom_bytes_per_row = (cols * 16).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let geom_row_stride_texels = geom_bytes_per_row / 16;
        let geom_staging_bytes = u64::from(geom_bytes_per_row) * u64::from(rows);
        if vertex_count_u64 > max_by_storage
            || vertex_count_u64 > max_by_buffer
            || vertex_count_u64 > max_by_dispatch
            || vertex_count_u64 > u64::from(u32::MAX)
            || max_render_cols * max_render_rows > u64::from(u32::MAX)
            || max_ib_bytes > limits.max_buffer_size
            || geom_staging_bytes > limits.max_storage_buffer_binding_size
            || geom_staging_bytes > limits.max_buffer_size
        {
            return None;
        }
        let vertex_count = vertex_count_u64 as u32;

        let width = size.x.abs().max(0.05);
        let height = size.y.abs().max(0.05);
        let rest_dx = width / ((cols - 1) as f32);
        let rest_dy = height / ((rows - 1) as f32);

        let seed_origin = params.origin;
        let initial_nodes =
            build_initial_cloth_sim_nodes(cols, rows, width, height, seed_origin, pins);
        let initial_geom_texels: Vec<[f32; 4]> = initial_nodes
            .iter()
            .map(|n| [n.pos_inv_mass[0], n.pos_inv_mass[1], n.pos_inv_mass[2], 0.0])
            .collect();

        let buf_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-cloth-sim-a"),
            contents: bytemuck::cast_slice(&initial_nodes),
            usage: buf_usage,
        });
        let buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-cloth-sim-b"),
            contents: bytemuck::cast_slice(&initial_nodes),
            usage: buf_usage,
        });

        let index_bufs = [
            OnceLock::new(),
            OnceLock::new(),
            OnceLock::new(),
            OnceLock::new(),
        ];
        let init_subdiv = params.render_subdivision.clamp(1, 4);
        let _ = index_bufs[(init_subdiv - 1) as usize]
            .get_or_init(|| create_subdivided_index_buffer(device, cols, rows, init_subdiv));

        let geom_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-cloth-geom-staging"),
            size: geom_staging_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let geom_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("relic-compute-cloth-geometry-image"),
            size: wgpu::Extent3d {
                width: cols,
                height: rows,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let geom_view = geom_texture.create_view(&Default::default());

        let sim_struct_size = std::mem::size_of::<ClothSimUniforms>();
        let sim_uniform_stride = uniform_ring_stride(device, sim_struct_size);
        let sim_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-cloth-sim-uniforms"),
            size: sim_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let colliders = GpuColliderState::new(device);

        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-cloth-sim-bgl"),
            entries: &[
                dynamic_uniform_entry(0, wgpu::ShaderStages::COMPUTE, sim_struct_size),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuClothSimNode>(),
                ),
                storage_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    false,
                    std::mem::size_of::<GpuClothSimNode>(),
                ),
                storage_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuBvhNode>(),
                ),
                storage_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuBvhTri>(),
                ),
                static_uniform_entry(
                    5,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<GpuPrimitiveBank>(),
                ),
            ],
        });
        let bg_a_to_b = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ab",
            &sim_bgl,
            (&sim_uniform_buf, sim_struct_size),
            (&buf_a, &buf_b),
            &colliders,
        );
        let bg_b_to_a = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ba",
            &sim_bgl,
            (&sim_uniform_buf, sim_struct_size),
            (&buf_b, &buf_a),
            &colliders,
        );

        let cloth_wgsl = format!(
            "{COLLIDER_COMMON_STRUCTS_WGSL}\n{CLOTH_COMPUTE_BINDINGS_WGSL}\n{COLLIDER_COMMON_FUNCS_WGSL}\n{CLOTH_COMPUTE_BODY_WGSL}"
        );
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-compute-cloth-cs"),
            source: wgpu::ShaderSource::Wgsl(cloth_wgsl.into()),
        });
        let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-cloth-cs-pl"),
            bind_group_layouts: &[Some(&sim_bgl)],
            immediate_size: 0,
        });
        let make_cs = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&compute_pl),
                module: &compute_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let predict_pipeline = make_cs("relic-compute-cloth-predict", "cs_predict");
        let project_pipeline = make_cs("relic-compute-cloth-project", "cs_project");
        let relax_pipeline = make_cs("relic-compute-cloth-relax", "cs_relax_edges");
        let polish_pipeline = make_cs("relic-compute-cloth-polish", "cs_polish_edges");
        let finalize_pipeline = make_cs("relic-compute-cloth-finalize", "cs_finalize");

        let pack_uniform = ClothPackUniforms {
            grid_stride: [cols, rows, vertex_count, geom_row_stride_texels],
        };
        let pack_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("relic-compute-cloth-pack-uniform"),
            contents: bytemuck::bytes_of(&pack_uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-cloth-pack-bgl"),
            entries: &[
                static_uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    std::mem::size_of::<ClothPackUniforms>(),
                ),
                storage_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    true,
                    std::mem::size_of::<GpuClothSimNode>(),
                ),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false, 16),
            ],
        });
        let pack_bg = Self::build_pack_bind_group(
            device,
            &pack_bgl,
            &pack_uniform_buf,
            &buf_a,
            &geom_staging_buf,
        );
        let pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-compute-cloth-pack-cs"),
            source: wgpu::ShaderSource::Wgsl(CLOTH_PACK_GEOM_WGSL.into()),
        });
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-cloth-pack-pl"),
            bind_group_layouts: &[Some(&pack_bgl)],
            immediate_size: 0,
        });
        let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relic-compute-cloth-pack-pipeline"),
            layout: Some(&pack_pl),
            module: &pack_shader,
            entry_point: Some("cs_pack_geom"),
            compilation_options: Default::default(),
            cache: None,
        });

        let draw_struct_size = std::mem::size_of::<ClothDrawUniforms>();
        let draw_uniform_stride = uniform_ring_stride(device, draw_struct_size);
        let draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("relic-compute-cloth-draw-uniforms"),
            size: draw_uniform_stride * u64::from(UNIFORM_RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-compute-cloth-draw-bgl"),
            entries: &[
                dynamic_uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, draw_struct_size),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-compute-cloth-draw-bg"),
            layout: &draw_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &draw_uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(draw_struct_size as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&geom_view),
                },
            ],
        });

        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relic-compute-cloth-render-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{CLOTH_RENDER_WGSL}\n{}", film_wgsl("u.film")).into(),
            ),
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("relic-compute-cloth-render-pl"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("relic-compute-cloth-render-pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &color_target(formats.color, None),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: formats.depth_state(true, wgpu::CompareFunction::LessEqual),
            multisample: formats.multisample(),
            multiview_mask: None,
            cache: None,
        });

        Some(Self {
            device: device.clone(),
            buffers: [buf_a, buf_b],
            index_bufs,
            geom_staging_buf,
            geom_bytes_per_row,
            geom_texture,
            geom_view,
            geom_tex_initialized: AtomicBool::new(false),
            initial_geom_texels,
            sim_uniform_buf,
            sim_uniform_stride,
            sim_slot_cursor: AtomicU32::new(0),
            sim_bgl,
            bg_a_to_b,
            bg_b_to_a,
            pack_bg,
            colliders,
            predict_pipeline,
            project_pipeline,
            relax_pipeline,
            polish_pipeline,
            finalize_pipeline,
            pack_pipeline,
            draw_uniform_buf,
            draw_uniform_stride,
            film: None,
            draw_slot_cursor: AtomicU32::new(0),
            draw_bg,
            render_pipeline,
            mask_source: (render_shader, render_pl),
            mask_pipeline: OnceLock::new(),
            cols,
            rows,
            vertex_count,
            width,
            height,
            seed_origin,
            rest_dx,
            rest_dy,
            pins,
            params,
        })
    }

    /// Number of horizontal control-grid columns (`>= 2`).
    #[inline]
    pub fn cols(&self) -> u32 {
        self.cols
    }

    /// Number of vertical control-grid rows (`>= 2`).
    #[inline]
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Total simulated PBD control-node count (`cols * rows`).
    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Clamped active bicubic render subdivision factor (`1..=4`).
    #[inline]
    pub fn render_subdivision(&self) -> u32 {
        self.params.render_subdivision.clamp(1, 4)
    }

    /// Rendered horizontal vertex columns after bicubic subdivision (`(cols - 1) * subdiv + 1`).
    #[inline]
    pub fn render_cols(&self) -> u32 {
        (self.cols - 1) * self.render_subdivision() + 1
    }

    /// Rendered vertical vertex rows after bicubic subdivision (`(rows - 1) * subdiv + 1`).
    #[inline]
    pub fn render_rows(&self) -> u32 {
        (self.rows - 1) * self.render_subdivision() + 1
    }

    /// Total rendered triangle index count (`(render_cols - 1) * (render_rows - 1) * 6`).
    #[inline]
    pub fn index_count(&self) -> u32 {
        (self.render_cols() - 1) * (self.render_rows() - 1) * 6
    }

    /// Active [`ClothPins`] boundary constraint preset.
    #[inline]
    pub fn pins(&self) -> ClothPins {
        self.pins
    }

    /// Read-only view of [`ClothParams`].
    #[inline]
    pub fn params(&self) -> &ClothParams {
        &self.params
    }

    /// Mutable access to [`ClothParams`] for interactive wind, bending, subdivision, or material
    /// tuning.
    #[inline]
    pub fn params_mut(&mut self) -> &mut ClothParams {
        &mut self.params
    }

    /// Replaces [`ClothParams`], pre-building the subdivided index buffer immediately if
    /// [`ClothParams::render_subdivision`] changed.
    pub fn set_params(&mut self, params: ClothParams) {
        self.params = params;
        let subdiv = self.render_subdivision();
        let _ = self.index_buf_for(subdiv);
    }

    /// GPU `STORAGE` buffer holding the latest compact `32 B` simulated control-node state.
    #[inline]
    pub fn current_vertex_buffer(&self) -> &wgpu::Buffer {
        &self.buffers[0]
    }

    /// `cols × rows` `Rgba32Float` control-grid Geometry Image texture (`xyz` = world position,
    /// `w` = active collider contact/support flag).
    #[inline]
    pub fn geometry_image(&self) -> &wgpu::Texture {
        &self.geom_texture
    }

    /// 2D texture view over [`Self::geometry_image`].
    #[inline]
    pub fn geometry_image_view(&self) -> &wgpu::TextureView {
        &self.geom_view
    }

    /// Reads back the `cols * rows` world-space control-grid positions from GPU memory (suitable
    /// for recording `GeometryVideo` frames).
    pub fn read_control_positions(&self, queue: &wgpu::Queue) -> Result<Vec<Vec3>, RenderError> {
        let nodes = read_gpu_pod_slice::<GpuClothSimNode>(
            &self.device,
            queue,
            &self.buffers[0],
            self.vertex_count as usize,
        )?;
        Ok(nodes
            .iter()
            .map(|n| Vec3::new(n.pos_inv_mass[0], n.pos_inv_mass[1], n.pos_inv_mass[2]))
            .collect())
    }

    /// Reads back the simulated control grid and reconstructs full `64 B` [`GpuClothVertex`]
    /// records with smooth area-weighted unit normals, `(u, v)` coordinates, and border-trimmed
    /// linear RGB vertex colors.
    pub fn read_vertices(&self, queue: &wgpu::Queue) -> Result<Vec<GpuClothVertex>, RenderError> {
        let nodes = read_gpu_pod_slice::<GpuClothSimNode>(
            &self.device,
            queue,
            &self.buffers[0],
            self.vertex_count as usize,
        )?;
        Ok(reconstruct_cloth_vertices(&nodes, self.cols, self.rows))
    }

    fn index_buf_for(&self, subdiv: u32) -> &wgpu::Buffer {
        let clamped = subdiv.clamp(1, 4);
        self.index_bufs[(clamped - 1) as usize].get_or_init(|| {
            create_subdivided_index_buffer(&self.device, self.cols, self.rows, clamped)
        })
    }

    fn build_pack_bind_group(
        device: &wgpu::Device,
        pack_bgl: &wgpu::BindGroupLayout,
        pack_uniform_buf: &wgpu::Buffer,
        src_buf: &wgpu::Buffer,
        staging_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("relic-compute-cloth-pack-bg"),
            layout: pack_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pack_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: staging_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn build_sim_bind_group(
        device: &wgpu::Device,
        label: &str,
        sim_bgl: &wgpu::BindGroupLayout,
        (sim_uniform_buf, sim_struct_size): (&wgpu::Buffer, usize),
        (src, dst): (&wgpu::Buffer, &wgpu::Buffer),
        colliders: &GpuColliderState,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: sim_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: sim_uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(sim_struct_size as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: colliders.bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: colliders.bvh_tris_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: colliders.primitive_bank_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_sim_bind_groups(&mut self, device: &wgpu::Device) {
        let sim_struct_size = std::mem::size_of::<ClothSimUniforms>();
        self.bg_a_to_b = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ab",
            &self.sim_bgl,
            (&self.sim_uniform_buf, sim_struct_size),
            (&self.buffers[0], &self.buffers[1]),
            &self.colliders,
        );
        self.bg_b_to_a = Self::build_sim_bind_group(
            device,
            "relic-compute-cloth-bg-ba",
            &self.sim_bgl,
            (&self.sim_uniform_buf, sim_struct_size),
            (&self.buffers[1], &self.buffers[0]),
            &self.colliders,
        );
    }

    /// Builds and uploads a flat pre-order SAH `TriMesh` BVH from `mesh` in world space so cloth
    /// vertices drape smoothly over concave triangle geometry in `O(log N)`.
    pub fn set_collider_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &MeshData,
    ) {
        if self.colliders.set_collider_mesh(device, queue, mesh) {
            self.rebuild_sim_bind_groups(device);
        }
    }

    /// Uploads up to [`super::MAX_GPU_COLLIDER_PRIMITIVES`] (`128`) world-space primitive rigid bodies
    /// (`Sphere`, `Box`, `Capsule`) into the hardware-broadcast uniform collider bank.
    pub fn set_collider_bodies(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        bodies: &[GpuColliderBody],
    ) {
        self.colliders.set_collider_bodies(queue, bodies);
    }

    /// Removes all `TriMesh` BVH triangles and primitive rigid-body colliders.
    pub fn clear_colliders(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.colliders.clear_colliders(device, queue) {
            self.rebuild_sim_bind_groups(device);
        }
    }

    /// Synchronizes all `PhysicsShape::TriMesh` and primitive (`Sphere`, `Box`, `Capsule`) rigid
    /// bodies from `world`.
    ///
    /// The `TriMesh` meshes of the last sync stay alive until the next call or
    /// [`Self::clear_colliders`], even if `world` is dropped first.
    pub fn sync_physics_world(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &PhysicsWorld,
    ) {
        if self.colliders.sync_physics_world(device, queue, world) {
            self.rebuild_sim_bind_groups(device);
        }
    }

    /// Advances the cloth simulation by `dt` seconds at simulation clock `time`, automatically
    /// subdividing into framerate-independent `480 Hz` (`6..=16`) PBD + swept-collision substeps
    /// and updating [`Self::geometry_image`] once at frame end.
    pub fn step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        time: f32,
    ) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        let substeps = ((clamped_dt * 480.0).ceil() as u32).clamp(6, 16);
        self.step_substeps(queue, encoder, clamped_dt, time, substeps);
    }

    /// Advances the cloth simulation by `dt` seconds split across `substeps` (`1..=32`) PBD
    /// `@workgroup_size(64)` substeps and copies the final control grid into [`Self::geometry_image`].
    pub fn step_substeps(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        time: f32,
        substeps: u32,
    ) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        if clamped_dt <= 0.0 {
            return;
        }
        let n_sub = substeps.clamp(1, 32);
        let sub_dt = clamped_dt / (n_sub as f32);
        let (has_sphere, sphere) = match self.params.sphere_collider {
            Some((center, radius)) => (1_u32, [center.x, center.y, center.z, radius.max(0.0)]),
            None => (0_u32, [0.0; 4]),
        };
        let pins_code = cloth_pins_code(self.pins);
        let bend_smoothing = self.params.bend_smoothing.clamp(0.0, 1.0);

        let workgroups = self.vertex_count.div_ceil(CLOTH_WORKGROUP_SIZE);
        let polish_wg_x = self.cols.div_ceil(8);
        let polish_wg_y = self.rows.div_ceil(8);

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-compute-cloth-step"),
                timestamp_writes: None,
            });

            for s in 0..n_sub {
                let sub_time = time + (s as f32) * sub_dt;
                let alpha_0 = (s as f32) / (n_sub as f32);
                let alpha_1 = ((s + 1) as f32) / (n_sub as f32);
                let uniforms = ClothSimUniforms {
                    grid_counts: [self.cols, self.rows, self.vertex_count, has_sphere],
                    rest_stiff_damp: [
                        self.rest_dx,
                        self.rest_dy,
                        self.params.stiffness.max(0.0),
                        self.params.damping.max(0.0),
                    ],
                    gravity_dt: [
                        self.params.gravity.x,
                        self.params.gravity.y,
                        self.params.gravity.z,
                        sub_dt,
                    ],
                    wind_turb: [
                        self.params.wind.x,
                        self.params.wind.y,
                        self.params.wind.z,
                        self.params.wind_turbulence,
                    ],
                    sphere,
                    time_sweep: [
                        sub_time,
                        self.params.collision_margin.max(0.002),
                        alpha_0,
                        alpha_1,
                    ],
                    origin_frame_dt: [
                        self.seed_origin.x,
                        self.seed_origin.y,
                        self.seed_origin.z,
                        clamped_dt,
                    ],
                    extent_pins: [self.width, self.height, pins_code, bend_smoothing],
                };
                let dyn_offset = next_ring_offset(&self.sim_slot_cursor, self.sim_uniform_stride);
                queue.write_buffer(
                    &self.sim_uniform_buf,
                    u64::from(dyn_offset),
                    bytemuck::bytes_of(&uniforms),
                );

                cpass.set_pipeline(&self.predict_pipeline);
                cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                cpass.dispatch_workgroups(workgroups, 1, 1);

                cpass.set_pipeline(&self.project_pipeline);
                for _ in 0..4 {
                    cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                    cpass.dispatch_workgroups(workgroups, 1, 1);
                    cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                    cpass.dispatch_workgroups(workgroups, 1, 1);
                }

                cpass.set_pipeline(&self.relax_pipeline);
                for _ in 0..6 {
                    cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                    cpass.dispatch_workgroups(workgroups, 1, 1);
                    cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                    cpass.dispatch_workgroups(workgroups, 1, 1);
                }

                cpass.set_pipeline(&self.polish_pipeline);
                for _ in 0..2 {
                    cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                    cpass.dispatch_workgroups(polish_wg_x, polish_wg_y, 1);
                    cpass.set_bind_group(0, &self.bg_a_to_b, &[dyn_offset]);
                    cpass.dispatch_workgroups(polish_wg_x, polish_wg_y, 1);
                }

                cpass.set_pipeline(&self.finalize_pipeline);
                cpass.set_bind_group(0, &self.bg_b_to_a, &[dyn_offset]);
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }

            // Once per step (after the final substep finishes), pack 256B-row-aligned control
            // texels (pos.xyz, contact_support_flag) for copy_buffer_to_texture.
            cpass.set_pipeline(&self.pack_pipeline);
            cpass.set_bind_group(0, &self.pack_bg, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.geom_staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.geom_bytes_per_row),
                    rows_per_image: Some(self.rows),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.geom_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.cols,
                height: self.rows,
                depth_or_array_layers: 1,
            },
        );
        self.geom_tex_initialized.store(true, Ordering::Release);
    }

    /// Zero-copy double-sided bicubic Cook-Torrance GGX draw of the cloth mesh using
    /// [`Lighting::default`].
    pub fn draw(&self, queue: &wgpu::Queue, pass: &mut wgpu::RenderPass<'_>, camera: &Camera) {
        self.draw_with_lighting(queue, pass, camera, &Lighting::default());
    }

    /// Grades the cloth with `film`. The caller draws it, so hand it the
    /// [`relic_core::Scene::film`] of the scene it hangs in.
    pub fn set_film(&mut self, film: Option<Film>) {
        self.film = film;
    }

    /// Zero-copy double-sided bicubic Cook-Torrance GGX draw of the cloth mesh using custom
    /// [`Lighting`].
    pub fn draw_with_lighting(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
        lighting: &Lighting,
    ) {
        pass.set_pipeline(&self.render_pipeline);
        self.draw_mesh(queue, pass, camera, lighting);
    }

    /// Marks the pixels the cloth covers, as [`Self::draw`] with the same `camera` places it, in
    /// TAA's reactive mask pass (`reactive_draws` of
    /// [`crate::Renderer::encode_with_composer_and_reactive_draws`]), so the TAA resolve takes
    /// it as drawn this frame rather than blending in where it was. The mask is not depth
    /// tested, so cloth hidden behind geometry marks it too. The mask pipeline is built on the
    /// first call.
    pub fn draw_taa_mask(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
    ) {
        let pipeline = self.mask_pipeline.get_or_init(|| {
            let (shader, layout) = &self.mask_source;
            reactive_mask_pipeline(
                &self.device,
                "relic-compute-cloth-taa-mask-pipeline",
                shader,
                layout,
                &[],
                "fs_mask",
            )
        });
        pass.set_pipeline(pipeline);
        self.draw_mesh(queue, pass, camera, &Lighting::default());
    }

    /// Uploads the draw uniforms and draws the cloth mesh with the pipeline set on `pass`.
    fn draw_mesh(
        &self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &Camera,
        lighting: &Lighting,
    ) {
        if !self.geom_tex_initialized.swap(true, Ordering::AcqRel) {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.geom_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&self.initial_geom_texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.cols * 16),
                    rows_per_image: Some(self.rows),
                },
                wgpu::Extent3d {
                    width: self.cols,
                    height: self.rows,
                    depth_or_array_layers: 1,
                },
            );
        }

        let subdiv = self.render_subdivision();
        let render_cols = (self.cols - 1) * subdiv + 1;
        let render_rows = (self.rows - 1) * subdiv + 1;
        let index_count = (render_cols - 1) * (render_rows - 1) * 6;
        let index_buf = self.index_buf_for(subdiv);

        let sun = lighting.sun_dir.normalize_or(Vec3::Y);
        let fog_range = (lighting.fog_far - lighting.fog_near).max(0.0);
        let uniforms = ClothDrawUniforms {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            sun_dir_diffuse: [sun.x, sun.y, sun.z, lighting.diffuse.max(0.0)],
            sun_color_spec: [
                lighting.sun_color[0],
                lighting.sun_color[1],
                lighting.sun_color[2],
                lighting.specular.max(0.0),
            ],
            ambient_rim: [
                lighting.ambient_color[0] * lighting.ambient.max(0.0),
                lighting.ambient_color[1] * lighting.ambient.max(0.0),
                lighting.ambient_color[2] * lighting.ambient.max(0.0),
                lighting.rim_light.max(0.0),
            ],
            albedo_metallic: [
                self.params.albedo[0],
                self.params.albedo[1],
                self.params.albedo[2],
                self.params.metallic.clamp(0.0, 1.0),
            ],
            mat_fog: [
                self.params.roughness.clamp(0.04, 1.0),
                lighting.fog_near,
                fog_range,
                0.0,
            ],
            fog_color: [
                lighting.fog_color[0],
                lighting.fog_color[1],
                lighting.fog_color[2],
                1.0,
            ],
            grid_subdiv: [self.cols, self.rows, subdiv, render_cols],
            film: FilmUniforms::new(self.film.as_ref(), camera.eye),
        };
        let dyn_offset = next_ring_offset(&self.draw_slot_cursor, self.draw_uniform_stride);
        queue.write_buffer(
            &self.draw_uniform_buf,
            u64::from(dyn_offset),
            bytemuck::bytes_of(&uniforms),
        );

        pass.set_bind_group(0, &self.draw_bg, &[dyn_offset]);
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }

    #[cfg(test)]
    fn overwrite_control_positions(&mut self, queue: &wgpu::Queue, positions: &[Vec3]) {
        assert_eq!(positions.len(), self.vertex_count as usize);
        let mut nodes = Vec::with_capacity(positions.len());
        for r in 0..self.rows {
            for c in 0..self.cols {
                let pinned = match self.pins {
                    ClothPins::TopEdge => r == 0,
                    ClothPins::TopCorners => r == 0 && (c == 0 || c + 1 == self.cols),
                    ClothPins::LeftFlagpole => c == 0,
                };
                let p = positions[(r * self.cols + c) as usize];
                nodes.push(GpuClothSimNode {
                    pos_inv_mass: [p.x, p.y, p.z, if pinned { 0.0 } else { 1.0 }],
                    prev_or_vel: [0.0; 4],
                });
            }
        }
        let raw = bytemuck::cast_slice(&nodes);
        queue.write_buffer(&self.buffers[0], 0, raw);
        queue.write_buffer(&self.buffers[1], 0, raw);
        self.initial_geom_texels = nodes
            .iter()
            .map(|n| [n.pos_inv_mass[0], n.pos_inv_mass[1], n.pos_inv_mass[2], 0.0])
            .collect();
        self.geom_tex_initialized.store(false, Ordering::Release);
    }
}

fn build_initial_cloth_sim_nodes(
    cols: u32,
    rows: u32,
    width: f32,
    height: f32,
    origin: Vec3,
    pins: ClothPins,
) -> Vec<GpuClothSimNode> {
    let mut nodes = Vec::with_capacity((cols * rows) as usize);
    let flag_cos = 0.5_f32;
    let flag_sin = 0.866_025_4_f32;

    for r in 0..rows {
        let v = (r as f32) / ((rows - 1) as f32);
        for c in 0..cols {
            let u = (c as f32) / ((cols - 1) as f32);
            let pinned = match pins {
                ClothPins::TopEdge => r == 0,
                ClothPins::TopCorners => r == 0 && (c == 0 || c + 1 == cols),
                ClothPins::LeftFlagpole => c == 0,
            };
            let inv_mass = if pinned { 0.0 } else { 1.0 };
            let local_pos = match pins {
                ClothPins::LeftFlagpole => Vec3::new(
                    -0.5 * width + u * width * flag_cos,
                    (0.5 - v) * height,
                    u * width * flag_sin,
                ),
                ClothPins::TopEdge | ClothPins::TopCorners => {
                    Vec3::new((u - 0.5) * width, (0.5 - v) * height, 0.0)
                }
            };
            let pos = local_pos + origin;
            nodes.push(GpuClothSimNode {
                pos_inv_mass: [pos.x, pos.y, pos.z, inv_mass],
                prev_or_vel: [0.0; 4],
            });
        }
    }
    nodes
}

fn reconstruct_cloth_vertices(
    nodes: &[GpuClothSimNode],
    cols: u32,
    rows: u32,
) -> Vec<GpuClothVertex> {
    let cols_usize = cols as usize;
    let rows_usize = rows as usize;
    let pos_at = |c: usize, r: usize| -> Vec3 {
        let p = nodes[r * cols_usize + c].pos_inv_mass;
        Vec3::new(p[0], p[1], p[2])
    };

    let mut out = Vec::with_capacity(nodes.len());
    for r in 0..rows_usize {
        let v = (r as f32) / ((rows - 1).max(1) as f32);
        for c in 0..cols_usize {
            let u = (c as f32) / ((cols - 1).max(1) as f32);
            let node = &nodes[r * cols_usize + c];
            let pl = pos_at(c.saturating_sub(1), r);
            let pr = pos_at((c + 1).min(cols_usize - 1), r);
            let pu = pos_at(c, r.saturating_sub(1));
            let pd = pos_at(c, (r + 1).min(rows_usize - 1));
            let n_sum = (pr - pl).cross(pu - pd);
            let unit_n = if n_sum.length_squared() > 1e-12 {
                n_sum.normalize()
            } else {
                Vec3::Z
            };
            let border = (u.min(1.0 - u).min(v.min(1.0 - v)) * 14.0).clamp(0.0, 1.0);
            let tint = 0.88 + 0.12 * border;

            out.push(GpuClothVertex {
                pos_inv_mass: node.pos_inv_mass,
                prev_or_vel: [
                    node.prev_or_vel[0],
                    node.prev_or_vel[1],
                    node.prev_or_vel[2],
                    0.0,
                ],
                normal_u: [unit_n.x, unit_n.y, unit_n.z, u],
                color_v: [tint, tint, tint, v],
            });
        }
    }
    out
}

fn create_subdivided_index_buffer(
    device: &wgpu::Device,
    cols: u32,
    rows: u32,
    subdiv: u32,
) -> wgpu::Buffer {
    let s = subdiv.clamp(1, 4);
    let r_cols = (cols - 1) * s + 1;
    let r_rows = (rows - 1) * s + 1;
    let indices = build_cloth_grid_indices(r_cols, r_rows);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("relic-compute-cloth-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    })
}

fn build_cloth_grid_indices(cols: u32, rows: u32) -> Vec<u32> {
    let quads = ((cols - 1) * (rows - 1)) as usize;
    let mut indices = Vec::with_capacity(quads * 6);
    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            let i00 = r * cols + c;
            let i10 = i00 + 1;
            let i01 = i00 + cols;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    indices
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};

    use glam::Quat;
    use relic_core::PerspectiveCamera;
    use relic_physics::{PhysicsShape, RigidBody};

    use super::*;
    use crate::compute::colliders::safe_unit_quat;
    use crate::compute::{build_test_curled_basin_mesh, curled_basin_height_at};
    use crate::{GpuContext, OffscreenTarget};

    pub(super) fn read_geometry_image_texels(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cloth: &GpuSpringCloth,
    ) -> Result<Vec<[f32; 4]>, RenderError> {
        let cols = cloth.cols();
        let rows = cloth.rows();
        let bpr = (cols * 16).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bpr) * u64::from(rows);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-cloth-geom-image-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: cloth.geometry_image(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(rows),
                },
            },
            wgpu::Extent3d {
                width: cols,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);

        let (tx, rx) = mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "receiver outlives poll; send error cannot be acted on inside callback"
            )]
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::Readback(e.to_string()))?
            .map_err(|e| RenderError::Readback(e.to_string()))?;

        let stride_texels = (bpr / 16) as usize;
        let out = {
            let mapped = staging
                .get_mapped_range(..)
                .map_err(|e| RenderError::Readback(e.to_string()))?;
            let all = bytemuck::cast_slice::<u8, [f32; 4]>(&mapped);
            let mut packed = Vec::with_capacity((cols * rows) as usize);
            for r in 0..(rows as usize) {
                let row_slice = &all[r * stride_texels..r * stride_texels + (cols as usize)];
                packed.extend_from_slice(row_slice);
            }
            packed
        };
        staging.unmap();
        Ok(out)
    }

    pub(super) fn eval_vs_bicubic_vertex(
        texels: &[[f32; 4]],
        cols: u32,
        rows: u32,
        subdiv: u32,
        rc: u32,
        rr: u32,
        enable_anti_dip: bool,
    ) -> (Vec3, Vec3) {
        let catmull_w = |t: f32| -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                0.5 * (-t + 2.0 * t2 - t3),
                0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
                0.5 * (t + 4.0 * t2 - 3.0 * t3),
                0.5 * (-t2 + t3),
            ]
        };
        let catmull_dw = |t: f32| -> [f32; 4] {
            let t2 = t * t;
            [
                0.5 * (-1.0 + 4.0 * t - 3.0 * t2),
                0.5 * (-10.0 * t + 9.0 * t2),
                0.5 * (1.0 + 8.0 * t - 9.0 * t2),
                0.5 * (-2.0 * t + 3.0 * t2),
            ]
        };
        let tex_at = |x: i32, y: i32| -> [f32; 4] { texels[(y as u32 * cols + x as u32) as usize] };
        let row_extrap_x = |gx: i32, cy: i32| -> Vec3 {
            if gx < 0 {
                2.0 * Vec3::from_slice(&tex_at(0, cy)[..3]) - Vec3::from_slice(&tex_at(1, cy)[..3])
            } else if gx >= cols as i32 {
                2.0 * Vec3::from_slice(&tex_at(cols as i32 - 1, cy)[..3])
                    - Vec3::from_slice(&tex_at(cols as i32 - 2, cy)[..3])
            } else {
                Vec3::from_slice(&tex_at(gx, cy)[..3])
            }
        };
        let ctrl_extrap = |gx: i32, gy: i32| -> Vec3 {
            if gy < 0 {
                2.0 * row_extrap_x(gx, 0) - row_extrap_x(gx, 1)
            } else if gy >= rows as i32 {
                2.0 * row_extrap_x(gx, rows as i32 - 1) - row_extrap_x(gx, rows as i32 - 2)
            } else {
                row_extrap_x(gx, gy)
            }
        };

        let cell_x = (rc / subdiv).min(cols - 2);
        let cell_y = (rr / subdiv).min(rows - 2);
        let fx = ((rc - cell_x * subdiv) as f32) / (subdiv as f32);
        let fy = ((rr - cell_y * subdiv) as f32) / (subdiv as f32);
        let (ix, iy) = (cell_x as i32, cell_y as i32);

        let wx = catmull_w(fx);
        let dwx = catmull_dw(fx);
        let wy = catmull_w(fy);
        let dwy = catmull_dw(fy);

        let mut p_cubic = Vec3::ZERO;
        let mut dp_du = Vec3::ZERO;
        let mut dp_dv = Vec3::ZERO;
        for j in 0..4 {
            let mut row_p = Vec3::ZERO;
            let mut drow_p = Vec3::ZERO;
            for i in 0..4 {
                let q = ctrl_extrap(ix - 1 + i as i32, iy - 1 + j as i32);
                row_p += q * wx[i];
                drow_p += q * dwx[i];
            }
            p_cubic += row_p * wy[j];
            dp_du += drow_p * wy[j];
            dp_dv += row_p * dwy[j];
        }

        let n_raw = dp_dv.cross(dp_du);
        let normal = if n_raw.length_squared() > 1e-16 {
            n_raw.normalize()
        } else {
            Vec3::Z
        };

        if !enable_anti_dip {
            return (p_cubic, normal);
        }
        let t00 = tex_at(ix, iy);
        let t10 = tex_at(ix + 1, iy);
        let t01 = tex_at(ix, iy + 1);
        let t11 = tex_at(ix + 1, iy + 1);
        let q11 = Vec3::from_slice(&t00[..3]);
        let q21 = Vec3::from_slice(&t10[..3]);
        let q12 = Vec3::from_slice(&t01[..3]);
        let q22 = Vec3::from_slice(&t11[..3]);
        let p_bilin = q11.lerp(q21, fx).lerp(q12.lerp(q22, fx), fy);
        let c = |w: f32| if w > 0.5 { 1.0 } else { 0.0 };
        let c_top = c(t00[3]) + (c(t10[3]) - c(t00[3])) * fx;
        let c_bot = c(t01[3]) + (c(t11[3]) - c(t01[3])) * fx;
        let contact_t = ((c_top + (c_bot - c_top) * fy) * 16.0).clamp(0.0, 1.0);
        (p_cubic.lerp(p_bilin, contact_t), normal)
    }

    #[test]
    fn gpu_spring_cloth_flagpole_waves_rightward_over_sphere_collider() -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (w, h) = (256_u32, 192_u32);
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, w, h, formats);

        let sphere_center = Vec3::new(0.25, -0.15, 0.55);
        let sphere_radius = 0.48_f32;
        let cloth_params = ClothParams::new()
            .with_gravity(Vec3::new(0.0, -3.5, 0.0))
            .with_wind(Vec3::new(11.0, 0.6, -1.5), 1.4)
            .with_springs(420.0, 2.6)
            .with_sphere_collider(Some((sphere_center, sphere_radius)))
            .with_material([0.90, 0.20, 0.24], 0.08, 0.38);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            48,
            32,
            Vec2::new(2.4, 1.5),
            ClothPins::LeftFlagpole,
            cloth_params,
        ) else {
            return Ok(());
        };
        assert_eq!(cloth.cols(), 48);
        assert_eq!(cloth.rows(), 32);
        assert_eq!(cloth.vertex_count(), 48 * 32);

        let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 50.0)
            .look_at(Vec3::new(0.0, 0.0, 4.6), Vec3::ZERO);

        let measure_centroid_x = |rgba: &[u8]| -> (usize, f64) {
            let mut count = 0_usize;
            let mut weighted_x = 0.0_f64;
            let mut total_w = 0.0_f64;
            for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                let lum = f64::from(px[0]) + f64::from(px[1]) + f64::from(px[2]);
                if lum > 30.0 {
                    let x = (i % (w as usize)) as f64;
                    weighted_x += x * lum;
                    total_w += lum;
                    count += 1;
                }
            }
            let mean_x = if total_w > 0.0 {
                weighted_x / total_w
            } else {
                0.0
            };
            (count, mean_x)
        };

        let mut enc0 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc0, wgpu::Color::BLACK);
            cloth.draw(&gpu.queue, &mut pass, &camera);
        }
        gpu.queue.submit([enc0.finish()]);
        let rgba0 = target.read_rgba(&gpu.device, &gpu.queue)?;
        let (lit0, centroid_x0) = measure_centroid_x(&rgba0);
        assert!(
            lit0 > 1_500,
            "frame 0 cloth banner must render visible lit triangles, got {lit0} pixels"
        );

        for step_i in 0..30_u32 {
            let mut step_enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(
                &gpu.queue,
                &mut step_enc,
                1.0 / 60.0,
                (step_i as f32) / 60.0,
            );
            gpu.queue.submit([step_enc.finish()]);
        }

        let mut enc30 = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = target.begin(&mut enc30, wgpu::Color::BLACK);
            cloth.draw(&gpu.queue, &mut pass, &camera);
        }
        gpu.queue.submit([enc30.finish()]);
        let rgba30 = target.read_rgba(&gpu.device, &gpu.queue)?;
        let (lit30, centroid_x30) = measure_centroid_x(&rgba30);

        assert!(
            lit30 > 1_500,
            "frame 30 cloth banner must remain visibly lit, got {lit30} pixels"
        );
        assert!(
            centroid_x30 > centroid_x0 + 12.0,
            "lit cloth pixels must shift rightward (+X) under +X wind (frame0_x={centroid_x0:.2}, frame30_x={centroid_x30:.2})"
        );

        let verts = cloth.read_vertices(&gpu.queue)?;
        let ctrl = cloth.read_control_positions(&gpu.queue)?;
        assert_eq!(ctrl.len(), verts.len());
        for (idx, (v, &cp)) in verts.iter().zip(ctrl.iter()).enumerate() {
            let col = (idx as u32) % cloth.cols();
            let pos = v.position();
            let n = v.normal();
            assert!((pos - cp).length() < 1e-6);
            assert!(
                pos.is_finite() && n.is_finite(),
                "vertex {idx} produced non-finite state: pos={pos:?}, n={n:?}"
            );
            assert!(
                (n.length() - 1.0).abs() < 1e-2,
                "vertex {idx} normal must be unit length, got {}",
                n.length()
            );
            if col == 0 {
                assert!(
                    v.inv_mass().abs() < 1e-6 && (pos.x + 1.2).abs() < 1e-5 && pos.z.abs() < 1e-5,
                    "flagpole column 0 vertex {idx} must stay pinned at (-1.2, y, 0.0), got {pos:?}"
                );
            } else {
                let dist_to_sphere = pos.distance(sphere_center);
                assert!(
                    dist_to_sphere >= sphere_radius - 1e-3,
                    "free cloth vertex {idx} penetrated sphere collider (dist={dist_to_sphere}, radius={sphere_radius})"
                );
            }
        }

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in cloth sim + render, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn gpu_cloth_zero_wind_freefall_drapes_above_curled_trimesh_rotated_box_and_capsule()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (flat_r, outer_r, floor_y, rim_y) = (1.80_f32, 4.20_f32, -1.75_f32, -0.25_f32);
        let basin = Arc::new(build_test_curled_basin_mesh(
            flat_r, outer_r, floor_y, rim_y, 32,
        ));

        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(Arc::clone(&basin)))
                .with_friction(0.70)
                .with_restitution(0.15),
        );

        let box_pos = Vec3::new(-0.65, floor_y + 0.36, 1.15);
        let box_he = Vec3::new(0.42, 0.36, 0.34);
        let box_rot = safe_unit_quat(Quat::from_rotation_y(0.62) * Quat::from_rotation_z(0.14));
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(box_he))
                .with_position(box_pos)
                .with_rotation(box_rot)
                .with_friction(0.68),
        );

        let cap_pos = Vec3::new(-0.15, floor_y + 0.38, 2.05);
        let cap_radius = 0.28_f32;
        let cap_hh = 0.44_f32;
        let cap_rot = safe_unit_quat(
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 * 0.85) * Quat::from_rotation_y(0.40),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::capsule(cap_radius, cap_hh))
                .with_position(cap_pos)
                .with_rotation(cap_rot)
                .with_friction(0.62),
        );

        let skin = 0.035_f32;
        let cloth_params = ClothParams::new()
            .with_origin(Vec3::new(0.60, -0.55, 0.0))
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(400.0, 2.8)
            .with_collision_margin(skin);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            48,
            32,
            Vec2::new(4.2, 1.5),
            ClothPins::LeftFlagpole,
            cloth_params,
        ) else {
            return Ok(());
        };

        cloth.set_collider_mesh(&gpu.device, &gpu.queue, &basin);
        cloth.set_collider_bodies(
            &gpu.device,
            &gpu.queue,
            &[GpuColliderBody::sphere(Vec3::new(0.0, 2.0, 0.0), 0.25)],
        );
        cloth.clear_colliders(&gpu.device, &gpu.queue);
        let gens_after_clear = cloth.colliders.bvh_upload_generations;

        for frame in 0..180_u32 {
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, 1.0 / 60.0, (frame as f32) / 60.0);
            gpu.queue.submit([enc.finish()]);
        }

        assert_eq!(
            cloth.colliders.bvh_upload_generations - gens_after_clear,
            1,
            "unchanged TriMesh bodies must not rebuild BVH or reallocate buffers across frames"
        );

        let verts = cloth.read_vertices(&gpu.queue)?;
        let mut elevated_ramp_vertices = 0_usize;
        let mut draped_on_bodies = 0_usize;

        for (idx, v) in verts.iter().enumerate() {
            let pos = v.position();
            assert!(pos.is_finite(), "vertex {idx} non-finite: {pos:?}");

            let r = pos.x.hypot(pos.z);
            let local_floor = curled_basin_height_at(r, flat_r, outer_r, floor_y, rim_y);
            assert!(
                pos.y >= local_floor + 0.005,
                "vertex {idx} clipped through curled TriMesh floor at r={r:.3}: y={:.4} < floor={local_floor:.4}",
                pos.y
            );
            if r > 2.35 && pos.y > floor_y + 0.08 {
                elevated_ramp_vertices += 1;
            }

            let local_box = box_rot.conjugate() * (pos - box_pos);
            let box_signed_axes = local_box.abs() - box_he;
            let box_outside_margin = box_signed_axes
                .x
                .max(box_signed_axes.y)
                .max(box_signed_axes.z);
            assert!(
                box_outside_margin >= -5e-3,
                "vertex {idx} penetrated rotated Box OBB: local={local_box:?}, he={box_he:?}"
            );
            if box_outside_margin < 0.08 && pos.y > floor_y + 0.30 {
                draped_on_bodies += 1;
            }

            let local_cap = cap_rot.conjugate() * (pos - cap_pos);
            let seg_pt = Vec3::new(0.0, local_cap.y.clamp(-cap_hh, cap_hh), 0.0);
            let cap_dist = local_cap.distance(seg_pt);
            assert!(
                cap_dist >= cap_radius - 5e-3,
                "vertex {idx} penetrated tilted Capsule: dist={cap_dist:.4} < radius={cap_radius:.4}"
            );
            if cap_dist < cap_radius + 0.08 && pos.y > floor_y + 0.30 {
                draped_on_bodies += 1;
            }
        }

        assert!(
            elevated_ramp_vertices >= 40,
            "outer cloth must rest on raised quadratic TriMesh ramp, got {elevated_ramp_vertices} vertices"
        );
        assert!(
            draped_on_bodies >= 10,
            "cloth must drape directly over rotated Box and Capsule bodies, got {draped_on_bodies} vertices"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in curled TriMesh cloth test, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn dynamic_moving_cannonball_deflects_gpu_cloth_along_travel_direction_without_penetration()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let formats = TargetFormats::default();
        let params = ClothParams::new()
            .with_gravity(Vec3::new(0.0, -3.0, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(360.0, 2.4)
            .with_collision_margin(0.035);

        let (cols, rows) = (32_u32, 24_u32);
        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            cols,
            rows,
            Vec2::new(2.0, 1.8),
            ClothPins::TopEdge,
            params,
        ) else {
            return Ok(());
        };
        let Some(mut control_cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            cols,
            rows,
            Vec2::new(2.0, 1.8),
            ClothPins::TopEdge,
            params,
        ) else {
            return Ok(());
        };

        let mut world = PhysicsWorld::new().with_gravity(Vec3::ZERO);
        let ball_radius = 0.42_f32;
        let ball_id = world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(ball_radius), 8.0)
                .with_position(Vec3::new(0.0, -0.15, -1.15))
                .with_velocity(Vec3::new(0.0, 0.0, 7.2))
                .with_damping(0.0, 0.0)
                .with_can_sleep(false),
        );

        let mut peak_center_z = 0.0_f32;
        for frame in 0..24_u32 {
            let dt = 1.0 / 60.0;
            let t = (frame as f32) * dt;
            let _ = world.step(dt);
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, t);
            control_cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);

            let Some(ball) = world.body(ball_id) else {
                continue;
            };
            let ball_pos = ball.position;
            let verts = cloth.read_vertices(&gpu.queue)?;
            for (idx, v) in verts.iter().enumerate() {
                if v.inv_mass() <= 0.0 {
                    continue;
                }
                let pos = v.position();
                let dist = pos.distance(ball_pos);
                assert!(
                    dist >= ball_radius - 1e-2,
                    "frame {frame}: dynamic cannonball at {ball_pos:?} penetrated cloth vertex {idx} at {pos:?} (dist={dist:.4} < r={ball_radius})"
                );
                let r = (idx as u32) / cols;
                let c = (idx as u32) % cols;
                if (12..=20).contains(&c) && (8..=18).contains(&r) {
                    peak_center_z = peak_center_z.max(pos.z);
                }
            }
        }

        let control_verts = control_cloth.read_vertices(&gpu.queue)?;
        let control_max_z = control_verts
            .iter()
            .map(|v| v.position().z)
            .fold(f32::NEG_INFINITY, f32::max);

        assert!(
            peak_center_z > 0.35 && peak_center_z > control_max_z + 0.30,
            "moving cannonball must deflect central cloth vertices forward along +Z (peak_z={peak_center_z:.3}, control_z={control_max_z:.3})"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in dynamic cannonball cloth test, got {validation_err:?}"
        );
        Ok(())
    }

    fn assert_cloth_structural_edges_and_bounds(
        verts: &[GpuClothVertex],
        cols: u32,
        rows: u32,
        rest_dx: f32,
        rest_dy: f32,
        max_stretch_ratio: f32,
        context: &str,
    ) {
        assert_eq!(verts.len(), (cols * rows) as usize);
        for (idx, v) in verts.iter().enumerate() {
            let p = v.position();
            assert!(
                p.is_finite() && p.abs().max_element() < 5.0,
                "{context}: vertex {idx} out of bounds or non-finite: {p:?}"
            );
        }
        let cols_usize = cols as usize;
        let rows_usize = rows as usize;
        for r in 0..rows_usize {
            for c in 0..cols_usize {
                let p = verts[r * cols_usize + c].position();
                if c + 1 < cols_usize {
                    let pr = verts[r * cols_usize + (c + 1)].position();
                    let d = p.distance(pr);
                    assert!(
                        d <= rest_dx * max_stretch_ratio,
                        "{context}: horizontal edge ({c},{r})->({},{r}) stretched to {d:.4} > {:.4}",
                        c + 1,
                        rest_dx * max_stretch_ratio
                    );
                }
                if r + 1 < rows_usize {
                    let pd = verts[(r + 1) * cols_usize + c].position();
                    let d = p.distance(pd);
                    assert!(
                        d <= rest_dy * max_stretch_ratio,
                        "{context}: vertical edge ({c},{r})->({c},{}) stretched to {d:.5} > {:.5}",
                        r + 1,
                        rest_dy * max_stretch_ratio
                    );
                }
            }
        }
    }

    #[test]
    fn fast_cannonball_at_30_fps_deflects_pbd_cloth_without_tunneling_or_glitch_spikes()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let floor_y = -1.75_f32;
        let basin = Arc::new(build_test_curled_basin_mesh(3.05, 5.65, floor_y, -0.38, 24));
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(basin))
                .with_friction(0.68)
                .with_restitution(0.22),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(12.0, 0.5, 12.0))).with_xyz(
                0.0,
                floor_y - 0.501,
                0.0,
            ),
        );

        let (cols, rows) = (48_u32, 32_u32);
        let size = Vec2::new(2.50, 1.46);
        let rest_dx = size.x / ((cols - 1) as f32);
        let rest_dy = size.y / ((rows - 1) as f32);
        let params = ClothParams::new()
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(420.0, 2.55)
            .with_collision_margin(0.035);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };
        let Some(mut control_cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };

        let dt = 1.0 / 30.0_f32;
        let speed = 21.5_f32;
        let flight_dir = Vec3::new(0.866_025_4, 0.0, -0.5);
        let impact_pt = Vec3::new(-0.625, 0.0, 1.082_531_7);
        let start_dist = 2.5 * speed * dt;
        let t_impact = start_dist / speed;
        let start_pos = impact_pt - flight_dir * start_dist;
        let launch_vel = flight_dir * speed - 0.5 * world.gravity * t_impact;

        world.add_body(
            RigidBody::dynamic(PhysicsShape::sphere(0.27), 5.2)
                .with_position(start_pos)
                .with_velocity(launch_vel)
                .with_damping(0.0, 0.0)
                .with_can_sleep(false),
        );

        let mut control_world = PhysicsWorld::new();
        control_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(0.1, 0.1, 0.1)))
                .with_xyz(0.0, -9.0, 0.0),
        );
        control_cloth.sync_physics_world(&gpu.device, &gpu.queue, &control_world);

        let mut peak_deflection = 0.0_f32;
        for frame in 0..30_u32 {
            let t = (frame as f32) * dt;
            let _ = world.step(dt);
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);

            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, t);
            control_cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);

            let verts = cloth.read_vertices(&gpu.queue)?;
            let ctrl_verts = control_cloth.read_vertices(&gpu.queue)?;

            assert_cloth_structural_edges_and_bounds(
                &verts,
                cols,
                rows,
                rest_dx,
                rest_dy,
                1.20,
                &format!("30fps cannonball frame {frame}"),
            );

            for (v, cv) in verts.iter().zip(ctrl_verts.iter()) {
                let defl = (v.position() - cv.position()).dot(flight_dir);
                peak_deflection = peak_deflection.max(defl);
            }
        }

        assert!(
            peak_deflection >= 0.22,
            "21.5 m/s cannonball at 30 FPS must deflect PBD cloth >= 0.22m without tunneling, got {peak_deflection:.4}m"
        );

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in 30 FPS swept cannonball cloth test, got {validation_err:?}"
        );
        Ok(())
    }

    #[test]
    fn masonry_blocks_dropped_on_settled_trimesh_floor_cloth_produce_zero_sandwich_spikes()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let floor_y = -1.75_f32;
        let basin = Arc::new(build_test_curled_basin_mesh(3.05, 5.65, floor_y, -0.38, 24));
        let mut world = PhysicsWorld::new();
        world.add_body(
            RigidBody::fixed(PhysicsShape::trimesh(basin))
                .with_friction(0.70)
                .with_restitution(0.15),
        );
        world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(12.0, 0.5, 12.0)))
                .with_xyz(0.0, floor_y - 0.501, 0.0)
                .with_friction(0.75),
        );

        let (cols, rows) = (48_u32, 32_u32);
        let size = Vec2::new(2.50, 1.46);
        let rest_dx = size.x / ((cols - 1) as f32);
        let rest_dy = size.y / ((rows - 1) as f32);
        let params = ClothParams::new()
            .with_origin(Vec3::new(0.45, floor_y + 0.78, 0.0))
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(420.0, 2.8)
            .with_collision_margin(0.035);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };

        let dt = 1.0 / 60.0_f32;
        for frame in 0..60_u32 {
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, (frame as f32) * dt);
            gpu.queue.submit([enc.finish()]);
        }

        for (pos, he, rot) in [
            (
                Vec3::new(-0.15, floor_y + 0.62, 0.65),
                Vec3::new(0.52, 0.10, 0.22),
                Quat::from_rotation_y(0.25),
            ),
            (
                Vec3::new(0.25, floor_y + 0.95, 1.05),
                Vec3::new(0.38, 0.12, 0.24),
                Quat::from_rotation_y(-0.48),
            ),
            (
                Vec3::new(0.05, floor_y + 1.32, 0.85),
                Vec3::new(0.22, 0.18, 0.22),
                Quat::from_rotation_y(0.75),
            ),
        ] {
            world.add_body(
                RigidBody::dynamic(PhysicsShape::box_shape(he), 4.8)
                    .with_position(pos)
                    .with_rotation(rot)
                    .with_friction(0.74)
                    .with_restitution(0.08),
            );
        }

        for frame in 0..180_u32 {
            let t = ((60 + frame) as f32) * dt;
            let _ = world.step(dt);
            cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);
        }

        let verts = cloth.read_vertices(&gpu.queue)?;
        assert_cloth_structural_edges_and_bounds(
            &verts,
            cols,
            rows,
            rest_dx,
            rest_dy,
            1.20,
            "180-frame masonry blocks on TriMesh floor cloth",
        );
        for (idx, v) in verts.iter().enumerate() {
            let pos = v.position();
            assert!(
                pos.y >= floor_y - 0.01,
                "vertex {idx} pushed below TriMesh floor ({floor_y}) under masonry blocks: y={:.4}",
                pos.y
            );
        }

        let mut box_world = PhysicsWorld::new();
        box_world.add_body(
            RigidBody::fixed(PhysicsShape::box_shape(Vec3::new(6.0, 0.5, 6.0)))
                .with_xyz(0.0, floor_y - 0.5, 0.0)
                .with_friction(0.72),
        );
        let Some(mut box_cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };
        for frame in 0..60_u32 {
            box_cloth.sync_physics_world(&gpu.device, &gpu.queue, &box_world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            box_cloth.step(&gpu.queue, &mut enc, dt, (frame as f32) * dt);
            gpu.queue.submit([enc.finish()]);
        }
        box_world.add_body(
            RigidBody::dynamic(PhysicsShape::box_shape(Vec3::new(0.46, 0.11, 0.24)), 5.0)
                .with_xyz(-0.05, floor_y + 0.60, 0.75)
                .with_rotation(Quat::from_rotation_y(0.35)),
        );
        for frame in 0..90_u32 {
            let t = ((60 + frame) as f32) * dt;
            let _ = box_world.step(dt);
            box_cloth.sync_physics_world(&gpu.device, &gpu.queue, &box_world);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            box_cloth.step(&gpu.queue, &mut enc, dt, t);
            gpu.queue.submit([enc.finish()]);
        }
        let box_verts = box_cloth.read_vertices(&gpu.queue)?;
        assert_cloth_structural_edges_and_bounds(
            &box_verts,
            cols,
            rows,
            rest_dx,
            rest_dy,
            1.20,
            "90-frame Box-on-Box floor cloth",
        );
        for (idx, v) in box_verts.iter().enumerate() {
            let pos = v.position();
            assert!(
                pos.y >= floor_y - 0.01,
                "Box-on-Box vertex {idx} pushed below static floor Box ({floor_y}): y={:.4}",
                pos.y
            );
        }

        let validation_err = pollster::block_on(error_scope.pop());
        assert!(
            validation_err.is_none(),
            "expected zero WebGPU validation errors in masonry block sandwich test, got {validation_err:?}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod bicubic_laplacian_tests {
    use std::sync::Arc;

    use relic_core::{OrthographicCamera, PerspectiveCamera};
    use relic_physics::{PhysicsShape, RigidBody};

    use super::tests::{eval_vs_bicubic_vertex, read_geometry_image_texels};
    use super::*;
    use crate::compute::build_test_curled_basin_mesh;
    use crate::{GpuContext, OffscreenTarget};

    #[test]
    fn bicubic_geometry_image_subdivision_interpolates_knots_and_produces_smooth_unit_normals()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let formats = TargetFormats::default();
        let target = OffscreenTarget::new(&gpu.device, 192, 128, formats);
        let camera = PerspectiveCamera::new(0.75, target.aspect(), 0.1, 40.0)
            .look_at(Vec3::new(0.0, 0.0, 4.2), Vec3::ZERO);

        let params = ClothParams::new()
            .with_wind(Vec3::new(8.5, 0.4, -1.8), 1.6)
            .with_springs(410.0, 2.5);
        assert_eq!(params.render_subdivision, 2);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            formats,
            48,
            32,
            Vec2::new(2.4, 1.5),
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };

        // Default subdiv=2 on 48x32 -> 95x63 mesh = 11,656 triangles.
        assert_eq!((cloth.render_cols(), cloth.render_rows()), (95, 63));
        assert_eq!(cloth.index_count() / 3, 11_656);

        // Dynamic set_params rebuilds index counts cleanly across subdiv = 1, 2, 4.
        cloth.set_params(params.with_render_subdivision(1));
        assert_eq!((cloth.render_cols(), cloth.render_rows()), (48, 32));
        assert_eq!(cloth.index_count() / 3, 2_914);

        cloth.set_params(params.with_render_subdivision(4));
        assert_eq!((cloth.render_cols(), cloth.render_rows()), (189, 125));
        assert_eq!(cloth.index_count() / 3, 46_624);

        for frame in 0..24_u32 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, 1.0 / 60.0, (frame as f32) / 60.0);
            gpu.queue.submit([enc.finish()]);
        }

        // Render all three subdivision tiers on GPU and assert visible lit coverage.
        for subdiv in [1_u32, 2_u32, 4_u32] {
            cloth.set_params(params.with_render_subdivision(subdiv));
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut rpass = target.begin(&mut enc, wgpu::Color::BLACK);
                cloth.draw(&gpu.queue, &mut rpass, &camera);
            }
            gpu.queue.submit([enc.finish()]);
            let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
            let lit = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2]) > 30)
                .count();
            assert!(
                lit > 1_200,
                "subdiv={subdiv} render must produce visible lit cloth pixels, got {lit}"
            );
        }

        let ctrl = cloth.read_control_positions(&gpu.queue)?;
        let texels = read_geometry_image_texels(&gpu.device, &gpu.queue, &cloth)?;
        assert_eq!(texels.len(), (48 * 32) as usize);

        // Verify exact knot interpolation across subdiv=1, 2, 4 and unit non-NaN normals across all 189x125 vertices.
        for subdiv in [1_u32, 2_u32, 4_u32] {
            let r_cols = (48 - 1) * subdiv + 1;
            let r_rows = (32 - 1) * subdiv + 1;
            let mut curved_midpoint_arch = 0.0_f32;
            for rr in 0..r_rows {
                for rc in 0..r_cols {
                    let (p, n) = eval_vs_bicubic_vertex(&texels, 48, 32, subdiv, rc, rr, true);
                    assert!(
                        p.is_finite() && n.is_finite() && (n.length() - 1.0).abs() < 1e-4,
                        "subdiv={subdiv} ({rc},{rr}) invalid pos={p:?} normal={n:?}"
                    );
                    if rc % subdiv == 0 && rr % subdiv == 0 {
                        let kc = (rc / subdiv) as usize;
                        let kr = (rr / subdiv) as usize;
                        let knot = ctrl[kr * 48 + kc];
                        assert!(
                            p.distance(knot) < 1e-5,
                            "subdiv={subdiv} knot ({kc},{kr}) drifted: got {p:?}, expected {knot:?}"
                        );
                    } else if subdiv == 4 && rc % 4 == 2 && rr % 4 == 0 {
                        let kc = (rc / 4) as usize;
                        let kr = (rr / 4) as usize;
                        let lin_mid = 0.5 * (ctrl[kr * 48 + kc] + ctrl[kr * 48 + kc + 1]);
                        curved_midpoint_arch = curved_midpoint_arch.max(p.distance(lin_mid));
                    }
                }
            }
            if subdiv == 4 {
                assert!(
                    curved_midpoint_arch > 1e-4,
                    "subdiv=4 free billowing cloth must exhibit smooth cubic arch beyond piecewise linear midpoints"
                );
            }
        }

        assert!(pollster::block_on(error_scope.pop()).is_none());
        Ok(())
    }

    #[test]
    fn bicubic_anti_dip_contact_guard_keeps_subdiv4_cloth_strictly_above_trimesh_floor()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let floor_y = -1.50_f32;
        let skin = 0.035_f32;
        let flat_floor = Arc::new(build_test_curled_basin_mesh(5.0, 6.0, floor_y, floor_y, 24));
        let mut world = PhysicsWorld::new();
        world.add_body(RigidBody::fixed(PhysicsShape::trimesh(flat_floor)).with_friction(0.75));

        let (cols, rows) = (32_u32, 20_u32);
        // Lay a 2.5m LeftFlagpole banner flat across the TriMesh floor so free columns rest in a
        // single layer on the floor while column 0 rises up the flagpole in a sharp L-bend.
        let params = ClothParams::new()
            .with_origin(Vec3::new(0.0, floor_y + 0.62, 0.0))
            .with_gravity(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(Vec3::new(4.0, 0.0, 0.0), 0.0)
            .with_springs(420.0, 3.2)
            .with_collision_margin(skin)
            .with_render_subdivision(4);

        let Some(mut cloth) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
            cols,
            rows,
            Vec2::new(2.5, 1.15),
            ClothPins::LeftFlagpole,
            params,
        ) else {
            return Ok(());
        };

        cloth.sync_physics_world(&gpu.device, &gpu.queue, &world);
        for frame in 0..100_u32 {
            if frame == 40 {
                cloth.params_mut().wind = Vec3::ZERO;
            }
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            cloth.step(&gpu.queue, &mut enc, 1.0 / 60.0, (frame as f32) / 60.0);
            gpu.queue.submit([enc.finish()]);
        }

        let texels = read_geometry_image_texels(&gpu.device, &gpu.queue, &cloth)?;
        let resting_knots: Vec<[f32; 4]> = texels
            .iter()
            .copied()
            .filter(|t| t[1] < floor_y + 0.055)
            .collect();
        assert!(
            resting_knots.len() >= 120,
            "curtain lower rows must pool on the TriMesh floor, got {}",
            resting_knots.len()
        );
        let flagged_resting = resting_knots.iter().filter(|t| t[3] > 0.5).count();
        assert!(
            flagged_resting * 10 >= resting_knots.len() * 9,
            "Geometry Image alpha must flag active collider contact on resting floor knots ({flagged_resting}/{})",
            resting_knots.len()
        );

        let min_knot_y = texels.iter().map(|t| t[1]).fold(f32::INFINITY, f32::min);
        let bare_tri_skin = (skin * 0.72).max(0.025);
        assert!(
            min_knot_y >= floor_y + bare_tri_skin - 1e-3,
            "control knots must stay above floor skin: min_knot_y={min_knot_y:.5}"
        );

        let r_cols = cloth.render_cols();
        let r_rows = cloth.render_rows();
        let mut min_guarded_y = f32::INFINITY;
        let mut min_unguarded_y = f32::INFINITY;
        for rr in 0..r_rows {
            for rc in 0..r_cols {
                let (p_guarded, n) = eval_vs_bicubic_vertex(&texels, cols, rows, 4, rc, rr, true);
                let (p_unguarded, _) =
                    eval_vs_bicubic_vertex(&texels, cols, rows, 4, rc, rr, false);
                assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4);
                min_guarded_y = min_guarded_y.min(p_guarded.y);
                min_unguarded_y = min_unguarded_y.min(p_unguarded.y);
            }
        }
        assert!(
            min_unguarded_y < min_knot_y - 5e-4,
            "unguarded Catmull-Rom L-bend should exhibit cubic downward overshoot (unguarded={min_unguarded_y:.5}, min_knot={min_knot_y:.5})"
        );
        assert!(
            min_guarded_y >= min_knot_y - 1e-5 && min_guarded_y >= floor_y + bare_tri_skin - 1e-3,
            "subdiv=4 anti-dip guard must prevent any subdivided vertex from dipping below floor skin (min_subdiv_y={min_guarded_y:.5}, min_knot_y={min_knot_y:.5})"
        );

        // Edge-on orthographic render check: zero rendered pixels may appear below floor_y + bare_tri_skin.
        let (img_w, img_h) = (256_u32, 256_u32);
        let target = OffscreenTarget::new(
            &gpu.device,
            img_w,
            img_h,
            TargetFormats {
                samples: 1,
                ..TargetFormats::default()
            },
        );
        let y_bottom = floor_y - 0.10;
        let y_top = floor_y + 0.50;
        let y_center = 0.5 * (y_bottom + y_top);
        let half_h = 0.5 * (y_top - y_bottom);
        let ortho_cam = OrthographicCamera::new(half_h, 4.0 / (y_top - y_bottom), 0.1, 20.0)
            .look_at(Vec3::new(0.0, y_center, 5.0), Vec3::new(0.0, y_center, 0.0))
            .into_camera();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut rpass = target.begin(&mut enc, wgpu::Color::BLACK);
            cloth.draw(&gpu.queue, &mut rpass, &ortho_cam);
        }
        gpu.queue.submit([enc.finish()]);
        let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;

        let skin_y = floor_y + bare_tri_skin - 0.003;
        let mut total_lit = 0_usize;
        for py in 0..img_h {
            let row_world_y = y_top - ((py as f32 + 0.5) / (img_h as f32)) * (y_top - y_bottom);
            for px in 0..img_w {
                let off = ((py * img_w + px) * 4) as usize;
                let lum =
                    u16::from(rgba[off]) + u16::from(rgba[off + 1]) + u16::from(rgba[off + 2]);
                if lum > 20 {
                    total_lit += 1;
                    assert!(
                        row_world_y >= skin_y,
                        "rendered subdiv=4 pixel ({px},{py}) at y={row_world_y:.4} dipped below floor skin {skin_y:.4}"
                    );
                }
            }
        }
        assert!(total_lit > 400, "orthographic side view must see lit cloth");
        assert!(pollster::block_on(error_scope.pop()).is_none());
        Ok(())
    }

    #[test]
    fn laplacian_anti_kink_filter_suppresses_nyquist_sawtooth_energy_without_boundary_shrinkage()
    -> Result<(), RenderError> {
        let Ok(gpu) = GpuContext::headless_compute() else {
            return Ok(());
        };
        let error_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (cols, rows) = (32_u32, 16_u32);
        let size = Vec2::new(1.86, 0.90);
        let dx = size.x / ((cols - 1) as f32);
        let dy = size.y / ((rows - 1) as f32);

        // Construct an isometric (-1)^c Nyquist sawtooth accordion where EVERY structural edge
        // has exact rest length dx (`dx_c^2 + (2*amp)^2 = dx^2`), so distance-only ±1 springs exert
        // zero initial restoring force while adjacent faces fold sharply out-of-plane.
        let amp = dx * 0.30;
        let dx_compressed = (dx * dx - 4.0 * amp * amp).sqrt();
        let mut seeded = Vec::with_capacity((cols * rows) as usize);
        for r in 0..rows {
            let y = (0.5 - (r as f32) / ((rows - 1) as f32)) * size.y;
            for c in 0..cols {
                let x = -0.5 * size.x + (c as f32) * dx_compressed;
                let z = if c == 0 {
                    0.0
                } else if c % 2 == 1 {
                    amp
                } else {
                    -amp
                };
                seeded.push(Vec3::new(x, y, z));
            }
        }

        let base_params = ClothParams::new()
            .with_gravity(Vec3::ZERO)
            .with_wind(Vec3::ZERO, 0.0)
            .with_springs(380.0, 1.5);

        let Some(mut unfiltered) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            base_params.with_bend_smoothing(0.0),
        ) else {
            return Ok(());
        };
        let Some(mut filtered) = GpuSpringCloth::try_new(
            &gpu.device,
            TargetFormats::default(),
            cols,
            rows,
            size,
            ClothPins::LeftFlagpole,
            base_params.with_bend_smoothing(0.22),
        ) else {
            return Ok(());
        };

        unfiltered.overwrite_control_positions(&gpu.queue, &seeded);
        filtered.overwrite_control_positions(&gpu.queue, &seeded);

        for frame in 0..6_u32 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            unfiltered.step(&gpu.queue, &mut enc, 1.0 / 60.0, (frame as f32) / 60.0);
            filtered.step(&gpu.queue, &mut enc, 1.0 / 60.0, (frame as f32) / 60.0);
            gpu.queue.submit([enc.finish()]);
        }

        let sawtooth_energy = |pos: &[Vec3]| -> f32 {
            let mut e = 0.0_f32;
            for r in 0..(rows as usize) {
                for c in 2..(cols as usize - 1) {
                    let pl = pos[r * (cols as usize) + (c - 1)];
                    let pc = pos[r * (cols as usize) + c];
                    let pr = pos[r * (cols as usize) + (c + 1)];
                    let lap = 0.5 * (pl + pr) - pc;
                    e += lap.length_squared();
                }
            }
            e
        };

        let pos_unfiltered = unfiltered.read_control_positions(&gpu.queue)?;
        let pos_filtered = filtered.read_control_positions(&gpu.queue)?;
        let e_unfiltered = sawtooth_energy(&pos_unfiltered);
        let e_filtered = sawtooth_energy(&pos_filtered);

        assert!(
            e_filtered < e_unfiltered * 0.15,
            "2D Laplacian anti-kink filter must suppress (-1)^c sawtooth energy by >85% vs bend_smoothing=0.0 (filtered={e_filtered:.6}, unfiltered={e_unfiltered:.6})"
        );

        // Verify free top/bottom boundary rows did not shrink inward along Y.
        let mid_col = (cols / 2) as usize;
        let top_y = pos_filtered[mid_col].y;
        let bot_y = pos_filtered[(rows as usize - 1) * (cols as usize) + mid_col].y;
        assert!(
            (top_y - bot_y) >= size.y * 0.98 - dy * 0.1,
            "opposite-pair Laplacian filter must never shrink free boundary edges inward (height={:.4}, initial={:.4})",
            top_y - bot_y,
            size.y
        );

        assert!(pollster::block_on(error_scope.pop()).is_none());
        Ok(())
    }
}
