//! Compact GPU vertex, cluster descriptor, uniform, and prepared-draw structs for
//! [`super::MeshletPass`].

use bytemuck::{Pod, Zeroable};
use relic_core::{MeshletCluster, MeshletVisibilityMode, Vertex};

use crate::mesh::{F16_MAX, InstanceData, MeshPipelineKey, encode_f16, encode_oct_snorm16};

/// Compact `24`-byte GPU meshlet vertex (`wgpu::Features::empty()`):
/// * `@location(0)` `Float32x3` (`12` B): local-space position
/// * `@location(1)` `Snorm16x2` (`4` B): octahedral unit normal
/// * `@location(2)` `Float16x2` (`4` B): half-float texture UV
/// * `@location(3)` `Uint32` (`4` B): `(lod_level << 24) | (cluster_id & 0x00ff_ffff)`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshletVertex {
    /// Local-space 3D position.
    pub pos: [f32; 3],
    /// Octahedral-encoded unit normal (`[-32767, 32767]`).
    pub normal_oct: [i16; 2],
    /// IEEE-754 binary16 texture coordinates.
    pub uv_f16: [u16; 2],
    /// Packed `(lod_level << 24) | (cluster_id & 0x00ff_ffff)` metadata for debug visualization.
    pub cluster_meta: u32,
}

const _: () = assert!(std::mem::size_of::<GpuMeshletVertex>() == 24);

impl GpuMeshletVertex {
    /// Packs a CPU [`Vertex`] together with its owning `cluster_id` and `lod_level`.
    #[inline]
    pub fn from_vertex(v: &Vertex, cluster_id: u32, lod_level: u32) -> Self {
        let encode_uv = |u: f32| -> u16 {
            if u.is_finite() {
                encode_f16(u.clamp(-F16_MAX, F16_MAX))
            } else {
                0
            }
        };
        Self {
            pos: v.pos,
            normal_oct: encode_oct_snorm16(v.normal),
            uv_f16: [encode_uv(v.uv[0]), encode_uv(v.uv[1])],
            cluster_meta: ((lod_level.min(255)) << 24) | (cluster_id & 0x00ff_ffff),
        }
    }
}

pub(super) const MESHLET_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Snorm16x2,
    2 => Float16x2,
    3 => Uint32
];

pub(super) const MESHLET_DEPTH_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![0 => Float32x3];

/// Compact `80`-byte (`5 × 16` B, 16-byte aligned) GPU cluster descriptor consumed by the compute
/// cluster culler (`--features compute`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshletCluster {
    /// Tight local-space bounding sphere `[cx, cy, cz, radius]`.
    pub bound_sphere: [f32; 4],
    /// Local-space normal-cone axis (`xyz`) and backface cutoff `sin(half_angle)` (`w`).
    pub cone_axis_cutoff: [f32; 4],
    /// Creation group sphere `[lx, ly, lz, lr]` for monotonic screen-space error projection.
    pub lod_bound: [f32; 4],
    /// Parent simplification group sphere `[px, py, pz, pr]` (`⊇ lod_bound`).
    pub parent_bound: [f32; 4],
    /// `[lod_error_bits, parent_error_bits_or_neg1, index_offset, triangle_count]`.
    pub errors_and_indices: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMeshletCluster>() == 80);

impl GpuMeshletCluster {
    /// Packs a CPU [`MeshletCluster`] into its 80-byte GPU representation.
    #[inline]
    pub fn from_cluster(c: &MeshletCluster) -> Self {
        let parent_err_encoded = if c.parent_error.is_finite() {
            c.parent_error.max(0.0)
        } else {
            -1.0_f32
        };
        Self {
            bound_sphere: [
                c.bound_center[0],
                c.bound_center[1],
                c.bound_center[2],
                c.bound_radius,
            ],
            cone_axis_cutoff: [
                c.cone_axis[0],
                c.cone_axis[1],
                c.cone_axis[2],
                c.cone_cutoff,
            ],
            lod_bound: c.lod_bound,
            parent_bound: c.parent_bound,
            errors_and_indices: [
                c.lod_error.max(0.0).to_bits(),
                parent_err_encoded.to_bits(),
                c.index_offset,
                c.triangle_count,
            ],
        }
    }
}

/// Per-draw `256`-byte PBR + transform uniform block bound at `@group(2) @binding(0)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MeshletDrawUniforms {
    /// Standard 192-byte Relic PBR instance material & TRS block.
    pub instance: InstanceData,
    /// `[debug_cluster_colors (1.0 or 0.0), 0.0, 0.0, 0.0]`.
    pub debug_flags: [f32; 4],
    /// Padding to `256` bytes (WebGPU dynamic uniform alignment).
    pub pad: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<MeshletDrawUniforms>() == 256);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct MeshletDepthUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub pos_scale_x: [f32; 4],
    pub scale_yz_pad: [f32; 4],
    pub rotation: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<MeshletDepthUniforms>() == 112);

/// Configuration for [`super::MeshletPass`] rasterization and material shading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MeshletConfig {
    /// Selects forward meshlet shading (`Forward`, default) or packed `R32Uint` visibility-buffer
    /// rasterization with analytical-barycentric deferred PBR resolve (`VisibilityBuffer`).
    pub visibility_mode: MeshletVisibilityMode,
}

impl MeshletConfig {
    /// Creates a default [`MeshletConfig`] ([`MeshletVisibilityMode::Forward`]).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            visibility_mode: MeshletVisibilityMode::Forward,
        }
    }

    /// Sets the meshlet rasterization & shading mode.
    #[inline]
    #[must_use]
    pub const fn with_visibility_mode(mut self, mode: MeshletVisibilityMode) -> Self {
        self.visibility_mode = mode;
        self
    }
}

/// Cached GPU upload of one [`relic_core::MeshletDag`].
#[derive(Debug)]
pub(crate) struct UploadedMeshletDag {
    pub vertex_buf: wgpu::Buffer,
    pub vertex_count: u32,
    #[cfg(feature = "compute")]
    pub cluster_buf: Option<wgpu::Buffer>,
    #[cfg(feature = "compute")]
    pub dag_index_buf: Option<wgpu::Buffer>,
    pub vis_index_buf: Option<wgpu::Buffer>,
    pub vis_index_count: u32,
    pub shadow_index_buf: wgpu::Buffer,
    pub shadow_index_count: u32,
    pub last_used_frame: u64,
}

/// CPU fallback dynamic index buffer for one prepared draw (`!supports_compute` or GPU cull off).
#[derive(Debug)]
pub(super) struct CpuFallbackDrawBuffer {
    pub index_buf: wgpu::Buffer,
    pub capacity: u32,
    pub index_count: u32,
}

/// Prepared per-frame draw command inside [`super::MeshletPass`].
#[derive(Clone, Copy, Debug)]
pub(in crate::meshlet) struct PendingCpuVisPair {
    pub dag_id: u64,
    pub idx_off: u32,
    pub inst_idx: u32,
    pub tri_count: u32,
    pub draw_slot: u32,
    pub double_sided: bool,
}

#[derive(Debug, Default)]
pub(in crate::meshlet) struct VisFrameStaging {
    pub needed_dags: Vec<u64>,
    pub instances: Vec<[f32; 16]>,
    pub draws: Vec<MeshletDrawUniforms>,
    pub cpu_pairs: Vec<PendingCpuVisPair>,
    pub mat_slots: Vec<Option<usize>>,
    pub view_proj: [[f32; 4]; 4],
    pub has_front: bool,
    pub has_back: bool,
    pub use_indirect: bool,
    pub max_gpu_emit: u32,
    pub sum_gpu_emit: u32,
}

#[derive(Clone, Debug)]
pub(in crate::meshlet) struct PreparedMeshletDraw {
    pub dag_id: u64,
    pub draw_uniform_offset: u32,
    pub depth_uniform_offset: u32,
    pub pipeline_key: MeshPipelineKey,
    pub solid_opaque: bool,
    pub debug_cluster_colors: bool,
    pub use_visbuf: bool,
    #[cfg(feature = "compute")]
    pub vis_inst_idx: u32,
    #[cfg(feature = "compute")]
    pub vis_draw_slot: u32,
    pub mat_tex_slot: Option<usize>,
    #[cfg(feature = "compute")]
    pub gpu_slot: Option<usize>,
    pub cpu_slot: Option<usize>,
}

/// Prepared shadow-tile draw command inside [`super::MeshletPass`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedMeshletShadowDraw {
    pub dag_id: u64,
    pub depth_uniform_offset: u32,
    pub double_sided: bool,
}
