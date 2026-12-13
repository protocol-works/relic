//! Lightmap support of [`SkinnedMeshPass`]: the UV stream of a lightmapped mesh and the atlas
//! rectangle of a draw.

use relic_core::MeshData;

use super::{GpuSkinVertex, SKIN_VERTEX_ATTRS, SkinnedDrawUniforms, SkinnedMeshPass};
use crate::mesh::lightmap_uv::{self, LIGHTMAP_UV_STRIDE};

/// Second vertex stream of the lit skinned pipelines: one lightmap UV per vertex.
const SKIN_LIGHTMAP_UV_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![5 => Float32x2];

/// Vertex buffers of the lit skinned pipelines; the shadow and outline pipelines read only the
/// first.
pub(super) fn lit_vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_VERTEX_ATTRS,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: LIGHTMAP_UV_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SKIN_LIGHTMAP_UV_ATTRS,
        }),
    ]
}

impl SkinnedDrawUniforms {
    /// Places the mesh's lightmap UVs inside the lightmap bound with its material:
    /// `uv * scale + offset` (see [`relic_core::Lightmap`]).
    #[inline]
    #[must_use]
    pub fn with_lightmap_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Self {
        self.lightmap_transform = [scale[0], scale[1], offset[0], offset[1]];
        self
    }
}

impl SkinnedMeshPass {
    /// Gives the uploaded `mesh_id` a lightmap UV stream built from `mesh` (the mesh it was
    /// uploaded from) if it has none yet, and returns whether `mesh_id` is uploaded. Call it
    /// before drawing with a lightmapped material bind group: until then the mesh reads its
    /// lightmap at one point. A mesh without lightmap UVs is read through its first UV set.
    pub fn ensure_lightmap_uvs(
        &mut self,
        device: &wgpu::Device,
        mesh_id: u64,
        mesh: &MeshData,
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_id) else {
            return false;
        };
        if entry.lightmap_uv_buf.is_none() {
            let capacity = entry.vertex_capacity;
            entry.lightmap_uv_buf = Some(lightmap_uv::create_buffer(device, mesh, capacity));
        }
        true
    }

    /// Number of uploaded meshes with a lightmap UV stream of their own.
    #[cfg(test)]
    pub(crate) fn lightmap_uv_stream_count(&self) -> usize {
        let streams = self.meshes.values();
        streams
            .filter(|mesh| mesh.lightmap_uv_buf.is_some())
            .count()
    }
}
