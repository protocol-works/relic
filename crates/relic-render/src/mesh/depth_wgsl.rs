//! Vertex-only opaque depth pre-pass WGSL and tracked draw helper for [`super::InstancedMeshPass`].
//!
//! Purely opaque meshes (`AlphaMode::Opaque` without alpha cutout or dithered LOD cross-fade)
//! establish exact nearest depth in a fragment-free pre-pass (`fragment: None`,
//! `CompareFunction::Less`, `depth_write_enabled: true`). The following color pass shades those
//! draws with `CompareFunction::Equal`, `depth_write_enabled: false`, and a `discard`-free
//! fragment shader variant so overdrawn fragments never execute multi-light PBR shading and TBDR
//! hardware hidden-surface removal / Early-Z remain unconditionally active.

use std::ops::Range;

use super::InstancedMeshPass;
use super::lean_wgsl::MeshShadingProfile;

/// Color-pass depth and shader mode for [`InstancedMeshPass`] draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum OpaqueColorMode {
    /// General pipeline supporting alpha-cutout `discard`, alpha-to-coverage, dithered LOD
    /// cross-fades, and translucent blends (`CompareFunction::LessEqual`).
    #[default]
    Standard,
    /// Purely solid opaque draw (`alpha_cutoff == 0`, `lod_fade == 0`, zero `discard`) when no
    /// depth pre-pass preceded the color pass (`CompareFunction::Less`, `depth_write: true`).
    Solid,
    /// Purely solid opaque draw shaded after the vertex-only depth pre-pass
    /// (`CompareFunction::Equal`, `depth_write: false`, zero `discard`).
    SolidAfterPrepass,
    /// Alpha-blended draw that writes depth and never drops a fragment (`alpha_cutoff == 0`,
    /// `lod_fade == 0`), so that what it hides is not shaded (`CompareFunction::LessEqual`,
    /// `depth_write: true`, zero `discard`).
    Blended,
}

/// Combined color-pass depth mode and internal PBR shader profile for [`InstancedMeshPass`] draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct MeshColorMode {
    pub(crate) opaque: OpaqueColorMode,
    pub(crate) profile: MeshShadingProfile,
    pub(crate) area_lights: bool,
    /// Whether the shader has only the filter of [`crate::ShadowQuality::Low`]: one tap, which
    /// needs neither the per-pixel rotation nor the blocker search of the others.
    pub(crate) single_tap_shadows: bool,
}

impl OpaqueColorMode {
    /// Which of the pipelines without `discard` it is; [`Self::Standard`] is none of them.
    pub(crate) const fn solid_index(self) -> usize {
        match self {
            Self::Standard | Self::Solid => 0,
            Self::SolidAfterPrepass => 1,
            Self::Blended => 2,
        }
    }
}

impl MeshColorMode {
    pub(crate) const STANDARD: Self = Self {
        opaque: OpaqueColorMode::Standard,
        profile: MeshShadingProfile::FullPhysical,
        area_lights: true,
        single_tap_shadows: false,
    };

    #[inline]
    pub(crate) const fn new(opaque: OpaqueColorMode, profile: MeshShadingProfile) -> Self {
        Self {
            opaque,
            profile,
            area_lights: false,
            single_tap_shadows: false,
        }
    }

    #[inline]
    pub(crate) const fn with_area_lights(mut self, area_lights: bool) -> Self {
        self.area_lights = area_lights;
        self
    }

    #[inline]
    pub(crate) const fn with_single_tap_shadows(mut self, single_tap: bool) -> Self {
        self.single_tap_shadows = single_tap;
        self
    }

    #[cfg(feature = "compute")]
    #[inline]
    pub(crate) const fn with_opaque(mut self, opaque: OpaqueColorMode) -> Self {
        self.opaque = opaque;
        self
    }
}

/// Vertex attributes read by [`DEPTH_PREPASS_WGSL`]: position only (`12` B of `20` B stride).
pub(crate) const DEPTH_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![0 => Float32x3];

/// Instance attributes read by [`DEPTH_PREPASS_WGSL`]: translation, scale, and unit quaternion
/// (`48` B of `192` B stride).
pub(crate) const DEPTH_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4
];

/// Vertex-only WGSL for the camera opaque depth pre-pass.
///
/// Shares the exact transform expression and `@invariant @builtin(position)` contract with
/// [`super::wgsl::MESH_VERTEX_WGSL`] so rasterized clip-space depth matches bit-for-bit under
/// `CompareFunction::Equal`.
pub(crate) const DEPTH_PREPASS_WGSL: &str = r#"
struct DepthCamera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: DepthCamera;

struct DepthVertIn {
    @location(0) pos: vec3<f32>,
    @location(3) inst_pos_emissive: vec4<f32>,
    @location(4) inst_scale_fog: vec4<f32>,
    @location(5) inst_rot: vec4<f32>,
};

struct DepthVertOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_depth(v: DepthVertIn) -> DepthVertOut {
    let scaled = v.pos * v.inst_scale_fog.xyz;
    let world_pos = v.inst_pos_emissive.xyz + quat_rotate(v.inst_rot, scaled);
    var out: DepthVertOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}
"#;

impl InstancedMeshPass {
    /// Records `instance_range` into an active camera depth pre-pass where `@group(0)` and the
    /// depth-only pipeline are already bound, deduplicating vertex/index buffer binds across
    /// consecutive ranges of the same geometry batch.
    pub(crate) fn draw_depth_prepass_tracked(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instance_range: Range<u32>,
        active_batch_ptr: &mut usize,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let batch_ptr = std::ptr::from_ref(self) as usize;
        if *active_batch_ptr != batch_ptr {
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, self.instance_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            *active_batch_ptr = batch_ptr;
        }
        pass.draw_indexed(0..self.index_count, 0, start..end);
    }

    /// Records a GPU-culled indirect depth draw from `compacted_instances` and `indirect_args` at
    /// `indirect_offset`, invalidating `active_batch_ptr` so subsequent non-indirect draws rebind
    /// their own instance buffer cleanly.
    #[cfg(feature = "compute")]
    pub(crate) fn draw_depth_prepass_indirect(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        compacted_instances: &wgpu::Buffer,
        indirect_args: &wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
        active_batch_ptr: &mut usize,
    ) {
        if self.index_count == 0 {
            return;
        }
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, compacted_instances.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        *active_batch_ptr = 0;
        pass.draw_indexed_indirect(indirect_args, indirect_offset);
    }

    /// Records a whole-draw GPU-culled indirect depth draw over `instance_range` inside
    /// `self.instance_buf` (`first_instance = 0` via buffer sub-slicing, requiring only
    /// [`wgpu::Features::empty()`]).
    #[cfg(feature = "compute")]
    pub(crate) fn draw_depth_prepass_indirect_slice(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instance_range: Range<u32>,
        indirect_args: &wgpu::Buffer,
        indirect_offset: wgpu::BufferAddress,
        active_batch_ptr: &mut usize,
    ) {
        let start = instance_range.start.min(self.count);
        let end = instance_range.end.min(self.count);
        if start >= end || self.index_count == 0 {
            return;
        }
        let stride = std::mem::size_of::<super::InstanceData>() as u64;
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_vertex_buffer(
            1,
            self.instance_buf
                .slice(u64::from(start) * stride..u64::from(end) * stride),
        );
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
        *active_batch_ptr = 0;
        pass.draw_indexed_indirect(indirect_args, indirect_offset);
    }
}
